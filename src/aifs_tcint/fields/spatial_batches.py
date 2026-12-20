"""Sample actual reissues while preserving the original forecast and valid time."""

from __future__ import annotations

import numpy as np
import torch

from .spatial_inputs import ForecastTiles
from .spatial_model import InnovationFilter, PathFilter, local_operators
from .spatial_rotation import Rotation
from .spatial_updates import Observations


class IssuedForecasts:
    """Prepare AIFS, operational fixes and satellite inputs independently of labels.

    Parameters
    ----------
    tiles : ForecastTiles
        Forecast-only archive with a mapping from issues to unique fields.
    period : str
        Development or test split.
    families : tuple of str
        Forecast predictor groups.
    operators : bool
        Precompute normalized spatial operators.
    observed : bool, optional
        Load operational observations. Disable for a forecast-only control.
    supplement : bool, optional
        Include the available training-only GOES scenes.
    prior_abi : bool, optional
        Pair the extra GOES scenes with eligible earlier observations.
    delays : bool, optional
        Link later observation snapshots to eligible earlier training forecasts.
    """

    def __init__(
        self,
        tiles: ForecastTiles,
        period: str,
        families: tuple[str, ...],
        operators: bool,
        observed: bool = True,
        supplement: bool = False,
        prior_abi: bool = False,
        delays: bool = False,
    ):
        """Cache the input images and forecast-to-query index for a single experiment."""
        self.tiles = tiles
        self.observations = (
            Observations(period, tiles, supplement, prior_abi, delays) if observed else None
        )
        self.inputs = tiles.features(families)
        self.context = tiles.context
        self.sample = tiles._tensor(tiles.mapping)
        self.count = tiles._tensor(tiles.counts)
        self.start = self.count.cumsum(0) - self.count
        self.order = tiles._tensor(np.argsort(tiles.mapping, kind="stable"))
        self.stencils = None
        if operators:
            self.stencils = torch.empty(
                (len(tiles.ids), 4, 28, 32, 32), device=tiles.device, dtype=torch.float16
            )
            for start in range(0, len(tiles.ids), 384):
                sl = slice(start, start + 384)
                self.stencils[sl] = local_operators(tiles.raw[sl], tiles.scales).clamp(-12, 12)
        self.channels = self.inputs.shape[1] + Observations.channels
        self.features = self.context.shape[1] + Observations.features
        self.rotation = Rotation(tiles, families, self.channels, self.features)
        self.families = families
        self.path = None
        tiles.planes.clear()

    def _sequence(self, ids, rows, turns, crop):
        """Prepare co-moving frames from the anchor only and inject known issue times."""
        if self.path is None:
            if self.families[0] != "state":
                raise ValueError("Path model requires the AIFS state first")
            mean, std = self.tiles.stats["grid"]
            fields = self.tiles._load("path")
            fields.sub_(mean).div_(std)
            fields[:, 0, 47:] = 0
            self.path = fields.nan_to_num_().clamp_(-8, 8).half()
            schedule = self.tiles.queries
            self.issue = (
                self.tiles._tensor(
                    (schedule.anchor_lead_hours - schedule.lead_from_as_of_hours).to_numpy(
                        copy=True
                    )
                )
                / 6
            )
        values = self.path[self.tiles.cycle[ids]]
        if turns:
            values = self.rotation.sequence(values, turns)
        if crop is not None:
            grid = crop[2]
            if turns:
                grid = torch.rot90(grid, turns, (2, 1))
                x, y = grid.unbind(-1)
                grid = torch.stack(((-y, x), (-x, -y), (y, -x))[turns - 1], dim=-1)
            flat = values.flatten(1, 2).float()
            values = torch.nn.functional.grid_sample(
                flat, grid, mode="nearest", align_corners=True
            )
            values = values.unflatten(1, (5, 57))
        return (
            values.float() if not values.is_cuda else values,
            self.tiles.steps[ids],
            self.issue[rows],
        )

    def select(self, ids: torch.Tensor, quantile: torch.Tensor | float) -> torch.Tensor:
        """Draw issue rows from within each unique forecast.

        Parameters
        ----------
        ids : torch.Tensor
            Indices into the forecast bank.
        quantile : torch.Tensor or float
            Fractional position within each forecast's issue list in [0, 1).

        Returns
        -------
        torch.Tensor
            Absolute query row indices, one per supplied forecast.
        """
        return self.order[self.start[ids] + (self.count[ids] * quantile).long()]

    def forward(self, model, rows, mode, turns=0, crop=None, later=None):
        """Calculate a normalized residual without any verification inputs.

        Parameters
        ----------
        model : torch.nn.Module
            Spatial network.
        rows : torch.Tensor
            Query indices.
        mode : str
            Control, fixes or observed.
        turns : int, optional
            Counterclockwise quarter turns for rotational augmentation.
        crop : tuple, optional
            Training-only translated weather inputs, operators and sensor grid.
        later : torch.Tensor, optional
            Indices of training-only later observation snapshots or minus one.

        Returns
        -------
        torch.Tensor
            Residual fields at the original issue coordinates.
        """
        ids = self.sample[rows]
        if mode == "control":
            images = self.inputs.new_zeros(len(rows), Observations.channels, 32, 32)
            context = self.context.new_zeros(len(rows), Observations.features)
        elif self.observations is not None:
            images, context = self.observations.inputs(rows, mode, later)
        else:
            raise ValueError("Observations were not loaded")
        if crop is None:
            weather = self.inputs[ids]
            stencils = self.stencils[ids] if self.stencils is not None else None
        else:
            weather, stencils, grid = crop
            images = torch.nn.functional.grid_sample(
                images.float(), grid, mode="nearest", align_corners=True
            ).half()
        planes = torch.cat((weather, images), dim=1)
        scalars = torch.cat((self.context[ids], context), dim=1)
        if turns:
            planes, scalars, stencils = self.rotation.augment(planes, scalars, stencils, turns)
        planes = planes.contiguous(memory_format=torch.channels_last)
        extra = (
            (self._sequence(ids, rows, turns, crop),)
            if isinstance(model, (PathFilter, InnovationFilter))
            else ()
        )
        if planes.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                residual = model(planes.bfloat16(), scalars, stencils, *extra)
        else:
            residual = model(planes.float(), scalars, stencils, *extra)
        return self.rotation.restore(residual, turns) if turns else residual

    @torch.no_grad()
    def validation(self, model, labels, mode, batch=192):
        """Screen training checkpoints using equal-frequency issue strata per forecast.

        Parameters
        ----------
        model : torch.nn.Module
            Candidate model with averaged weights.
        labels : Verification
            Independent development targets and matched query counts.
        mode : str
            Input condition for the experiment.
        batch : int, optional
            Number of reissues per forward pass.

        Returns
        -------
        torch.Tensor
            Approximate calibration score per channel. Final comparisons
            replay every issue in the frozen archive.
        """
        model.eval()
        scores = []
        quantiles = (0.5,) if mode == "control" else (0.125, 0.375, 0.625, 0.875)
        for q in quantiles:
            rows = self.select(labels.valid, q)
            residual = torch.cat([self.forward(model, r, mode) for r in rows.split(batch)])
            scores.append(labels.score(residual))
        return torch.stack(scores).mean(0)
