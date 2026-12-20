"""Build causal predictor planes and storm-balanced verification weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..baseline.baseline_dataset import BASELINE_FEATURE_NAMES
from ..paths import confine
from .field_archive import ROOT, inventory
from .field_data import OUTPUTS
from .spatial_archive import SPATIAL


def storm_weights(storm: pd.Series, counts: np.ndarray) -> np.ndarray:
    """Allocate equal mass to each cyclone, then to its matched reissues.

    Parameters
    ----------
    storm : pandas.Series
        Cyclone per unique forecast in storage order.
    counts : numpy.ndarray
        Number of verified queries per forecast, zero when unavailable.

    Returns
    -------
    numpy.ndarray
        Nonnegative weights summing to one if there is at least one pair.
    """
    mass = pd.Series(counts, dtype=float)
    total = mass.groupby(storm.reset_index(drop=True)).transform("sum")
    mass = (mass / total).fillna(0)
    return mass.to_numpy() / max(mass.sum(), 1)


def forecast_context(context: np.ndarray) -> np.ndarray:
    """Restrict the spatial control to raw forecast variables.

    Parameters
    ----------
    context : numpy.ndarray
        Archived context matrix, including observation-derived columns.

    Returns
    -------
    numpy.ndarray
        Lead, intensity, intensity tendency, position and motion from AIFS.
        CARQ, satellite measurements and missingness indicators are excluded.
    """
    names = (
        "lead_hours",
        "raw_aifs_wind_kt",
        "raw_aifs_pressure_hpa",
        "aifs_wind_change_kt",
        "aifs_pressure_change_hpa",
        "aifs_latitude_deg",
        "aifs_longitude_sin",
        "aifs_longitude_cos",
        "aifs_motion_east_kmh",
        "aifs_motion_north_kmh",
    )
    return context[:, [BASELINE_FEATURE_NAMES.index(key) for key in names]]


def solar_context(times: pd.Series, centers: np.ndarray) -> np.ndarray:
    """Represent location and the daily and annual phase at forecast validity.

    Parameters
    ----------
    times : pandas.Series
        Valid times in UTC.
    centers : numpy.ndarray
        Longitude and latitude of the AIFS trajectory, in degrees.

    Returns
    -------
    numpy.ndarray
        Location, local solar time, season and synoptic cycle per forecast.
    """
    stamp = pd.to_datetime(times, utc=True)
    longitude, latitude = centers.T
    utc = stamp.dt.hour.to_numpy() * np.pi / 12
    solar = utc + np.deg2rad(longitude)
    season = (stamp.dt.dayofyear.to_numpy() - 1) * 2 * np.pi / 365.25
    return np.column_stack(
        [latitude, *[fn(angle) for angle in (utc, solar, season) for fn in (np.cos, np.sin)]]
    )


def _moments(values: torch.Tensor, fit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate finite moments over fit samples and spatial dimensions only."""
    selected = values[fit]
    axes = (0, *range(2, selected.ndim))
    mean = torch.nanmean(selected, dim=axes, keepdim=True).nan_to_num()
    scale = torch.nanmean((selected - mean).square(), dim=axes, keepdim=True).sqrt()
    return mean, scale.nan_to_num().clamp_min(1e-9)


def _blur(raw: torch.Tensor, width: int) -> torch.Tensor:
    """Average a square neighborhood without artificial zero values at edges."""
    return F.avg_pool2d(raw, width, stride=1, padding=width // 2, count_include_pad=False)


class ForecastTiles:
    """Index causal forecast inputs separately from labels and verification support.

    Parameters
    ----------
    period : str
        Prepared development or test inventory.
    device : str
        Torch device for feature construction.
    stats : dict, optional
        Fit-only normalization parameters, mandatory for test inference.
    """

    def __init__(self, period: str, device: str, stats: dict | None = None):
        """Align unique samples to reissues and normalize predictor families."""
        if period != "development" and stats is None:
            raise ValueError("Test features require fitted statistics")
        self.device = device
        self.path = confine(SPATIAL / period, must_exist=True)
        self.source = confine(ROOT / period, must_exist=True)
        self.ids = np.load(self.path / "samples.npy")
        self.queries = pd.read_csv(self.source / "queries.csv")
        ids, mapping, counts = np.unique(
            self.queries.sample_index, return_inverse=True, return_counts=True
        )
        if not np.array_equal(self.ids, ids):
            raise ValueError("Forecast index mismatch")
        self.mapping = mapping
        self.counts = counts
        samples, _ = inventory(period)
        self.rows = samples.iloc[ids].reset_index(drop=True)
        self.fit = self._tensor(self.rows.temporal_role.eq("fit").to_numpy(copy=True))
        self.steps = self._tensor(self.rows.patch_time_index.to_numpy(copy=True))
        with np.load(self.source / "predictors.npz") as values:
            self.centers = values["centers"][ids]
            self.cycle = self._tensor(values["initial_index"][ids])
            positions = self.queries.groupby("sample_index", sort=True).as_of_time.idxmin()
            fixed = forecast_context(values["context"][positions])
        context = self._tensor(
            np.column_stack([fixed, solar_context(self.rows.valid_time, self.centers)])
        ).float()
        current = self._load("current")
        self.raw = current[:, : len(OUTPUTS)].contiguous()
        self.smooth = (_blur(self.raw, 3) - self.raw).contiguous()
        if stats is None:
            with np.load(ROOT / "replay/development/maps/field_errors.npz") as archive:
                if tuple(archive["channels"]) != OUTPUTS:
                    raise ValueError("Field order changed")
                scales = self._tensor(archive["scales"]).float().view(1, -1, 1, 1)
            stats = {
                "grid": _moments(current, self.fit),
                "context": _moments(context, self.fit),
                "scales": scales,
            }
        self.stats = stats
        self.scales = stats["scales"]
        mean, std = stats["context"]
        self.context = torch.cat(
            [((context - mean) / std).nan_to_num().clamp(-5, 5), torch.isnan(context).float()],
            1,
        )
        mean, std = stats["grid"]
        normalized = (current - mean) / std
        normalized[:, 29:] *= self._load("current_mask")
        self.planes = {"state": self._pack(normalized)}
        del current, normalized

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        """Copy an archive array to the selected training device."""
        return torch.as_tensor(arr, device=self.device)

    def _load(self, name: str) -> torch.Tensor:
        """Read a verified history tensor from the local cache."""
        return self._tensor(np.load(self.path / f"{name}.npy"))

    @staticmethod
    def _pack(values: torch.Tensor) -> torch.Tensor:
        """Store normalized images as finite half-precision channel-last planes."""
        return values.clamp(-8, 8).to(dtype=torch.float16, memory_format=torch.channels_last)

    def _change(self, name: str, reference: torch.Tensor, divisor: float) -> torch.Tensor:
        """Standardize a change on the mutual support and append a coverage flag."""
        mask = self._load(name + "_mask")
        delta = (self._load(name) - reference) / (divisor * self.scales)
        return self._pack(torch.cat([delta * mask, mask], 1))

    def features(self, families: tuple[str, ...]) -> torch.Tensor:
        """Stack spatial features with a common physical grid and causal time origin.

        Parameters
        ----------
        families : tuple of str
            Predictor groups to combine in the given order.

        Returns
        -------
        torch.Tensor
            Half-precision normalized predictors in batch, channel, y, x order.
        """
        for family in families:
            if family in self.planes:
                continue
            if family == "texture":
                self.planes[family] = self._pack(
                    torch.cat(
                        [
                            self.smooth / (0.25 * self.scales),
                            (_blur(self.raw, 7) - self.raw) / self.scales,
                        ],
                        1,
                    )
                )
            elif family == "anomaly":
                anomaly = self.raw - self.raw.mean((2, 3), keepdim=True)
                self.planes[family] = self._pack(anomaly / (3 * self.scales))
            elif family == "vortex":
                origin = self._tensor(np.load(self.source / "initial.npy")[:, :28])
                self.planes[family] = self._pack(
                    (self.raw - origin[self.cycle]) / (3 * self.scales)
                )
            elif family in ("prior1", "prior2", "prior3", "prior4"):
                self.planes[family] = self._load(family)[self.cycle]
            elif family == "position":
                axis = torch.arange(32, device=self.device) - 15.5
                x, y = torch.meshgrid(axis, axis, indexing="xy")
                r = torch.sqrt(x * x + y * y)
                geom = torch.stack(
                    [x / 16, y / 16, r / 16, x / r, y / r, torch.exp(-r.square() / 32)]
                )
                self.planes[family] = self._pack(geom[None]).expand(len(self.ids), -1, -1, -1)
            elif family in ("start", "earlier", "end", "lagged"):
                factor = {"start": 4, "earlier": 2, "end": 2, "lagged": 1}[family]
                self.planes[family] = self._change(family, self.raw, factor)
            elif family in ("background", "previous"):
                change = self._change(
                    family, self._load("start"), 1 if family == "background" else 2
                )
                self.planes[family] = change * self._load("start_mask")
            else:
                raise ValueError(f"Unknown feature family {family}")
        # Pack once, including broadcast coordinate planes, to limit peak GPU memory.
        channels = sum(self.planes[key].shape[1] for key in families)
        combined = torch.empty(
            (len(self.ids), channels, 32, 32),
            device=self.device,
            dtype=torch.float16,
            memory_format=torch.channels_last,
        )
        first = 0
        for key in families:
            plane = self.planes[key]
            combined[:, first : first + plane.shape[1]].copy_(plane)
            first += plane.shape[1]
        return combined


class Verification:
    """Load the common analysis targets independently of model inputs.

    Parameters
    ----------
    tiles : ForecastTiles
        Forecast archive to evaluate.
    """

    def __init__(self, tiles: ForecastTiles):
        """Build normalized training labels and exact query multiplicities."""
        analysis = np.load(tiles.source / "analysis.npy", mmap_mode="r")
        self.truth = tiles._tensor(analysis[tiles.ids])
        with np.load(tiles.source / "verification.npz") as values:
            self.mask = tiles._tensor(values["mask"][tiles.ids])
        self.target = ((self.truth - tiles.raw) / tiles.scales).masked_fill(~self.mask, 0)
        matched = self.mask.any((1, 2, 3))
        self.train = torch.where(matched & tiles.fit)[0]
        self.valid = torch.where(matched & ~tiles.fit)[0]
        idx = self.valid.cpu().numpy()
        weights = storm_weights(tiles.rows.storm_id.iloc[idx], tiles.counts[idx])
        self.weight = tiles._tensor(weights).float()
        self.reference = self.score(torch.zeros_like(self.target[self.valid]))

    def score(self, residual: torch.Tensor) -> torch.Tensor:
        """Score a normalized increment on the fixed storm-balanced verification set.

        Parameters
        ----------
        residual : torch.Tensor
            Predicted corrections ordered by valid forecast index.

        Returns
        -------
        torch.Tensor
            Per-variable mean normalized squared error.
        """
        errors = (residual - self.target[self.valid]).square()
        mask = self.mask[self.valid]
        return (((errors * mask).sum((2, 3)) / mask.sum((2, 3))) * self.weight[:, None]).sum(0)
