"""Express recent operational and satellite observations in forecast coordinates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .delays import delayed_pairs
from .inputs import ForecastTiles
from .observations import SENSORS, SIZE, episode_inputs


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute eastward and northward displacements in quarter-degree cells.

    Parameters
    ----------
    a, b : numpy.ndarray
        Two arrays of longitude and latitude pairs.

    Returns
    -------
    numpy.ndarray
        Wrapped horizontal displacements from b to a.
    """
    delta = a - b
    delta[..., 0] = (delta[..., 0] + 180) % 360 - 180
    return delta * 4


def storm_position(track: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Evaluate an AIFS trajectory at the observation time.

    Parameters
    ----------
    track : numpy.ndarray
        Longitude, latitude, wind and pressure for all five forecast steps.
    hours : numpy.ndarray
        Signed hours after initialization. For an image preceding the current
        cycle, extrapolation is limited to one step of the forecast motion.

    Returns
    -------
    numpy.ndarray
        Estimated longitude and latitude of the forecast center.
    """
    phase = np.clip(hours / 6, -1, 4)
    left = np.clip(np.floor(phase).astype(int), 0, 3)
    rows = np.arange(len(hours))
    start = track[rows, left, :2]
    end = track[rows, left + 1, :2]
    return start + difference(end, start) * ((phase - left) * 0.25)[:, None]


def align_image(values: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Place a sensor image at its measured offset from the AIFS track.

    Parameters
    ----------
    values : torch.Tensor
        Satellite measurements and support masks on a fix-centered grid.
    offset : torch.Tensor
        Fix center minus forecast center, east and north in cells.

    Returns
    -------
    torch.Tensor
        Co-moving 32 by 32 forecast grid, zero outside observation coverage.
    """
    axis = torch.arange(32, device=values.device) - 15.5
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), dim=-1)
    grid = (xy - offset[:, None, None, :]) / ((values.size(-1) - 1) * 0.5)
    return F.grid_sample(values.float(), grid.float(), align_corners=True)


def fix_features(track, latest, step, age, context):
    """Compare CARQ wind, pressure, displacement, motion and size with AIFS.

    Parameters
    ----------
    track : numpy.ndarray
        Five forecast points per issue, longitude, latitude, knots and hPa.
    latest : numpy.ndarray
        Latest eligible zero-hour operational structure vectors.
    step, age : numpy.ndarray
        Latest fix index on the AIFS path and age in hours.
    context : numpy.ndarray
        Previously verified anchor and fix-history features.

    Returns
    -------
    numpy.ndarray
        Normalized, issue-specific observations. The first four entries
        are displacement and six-hour motion discrepancies in forecast cells.
    """
    rows = np.arange(len(step))
    current = track[rows, step]
    nxt = track[rows, step + 1]
    offset = difference(latest[:, :2], current[:, :2])
    movement = difference(nxt[:, :2], current[:, :2])
    motion = latest[:, 7:9] * (6 * 1.852 / 27.83)
    motion[:, 0] /= np.cos(np.deg2rad(latest[:, 1]))
    innovation = (latest[:, 2:4] - current[:, 2:4]) / [20, 15]
    radius = latest[:, 9:] / np.repeat([120, 75, 40], 4)
    strength = (latest[:, 2:7] - [60, 990, 1010, 180, 40]) / [35, 25, 5, 100, 30]
    history = context[:, 311:327] / np.tile([12, 12, 2, 2], 4)
    values = np.column_stack(
        [
            offset,
            motion - movement,
            innovation,
            strength,
            radius,
            motion / 5,
            context[:, 309:311],
            context[:, 14:16] / [20, 15],
            history,
            age / 3,
            step,
            np.ones(len(step)),
        ]
    )
    return np.nan_to_num(values, nan=0).clip(-5, 5).astype(np.float32)


def _fix_planes(latest, features):
    """Encode the radial structure and asymmetry of the operational fix."""
    axis = torch.arange(32, device=latest.device) - 15.5
    x = axis[None, None, :] - features[:, 0, None, None]
    y = axis[None, :, None] - features[:, 1, None, None]
    dx = x * torch.deg2rad(latest[:, 1, None, None]).cos()
    distance = (dx.square() + y.square() + 0.25).sqrt()
    east, north = dx / distance, y / distance
    # Quadrants are NE, SE, SW, NW. Interpolate at the quadrant boundaries.
    weights = (
        torch.stack(
            [
                (1 + east) * (1 + north),
                (1 + east) * (1 - north),
                (1 - east) * (1 - north),
                (1 - east) * (1 + north),
            ],
            dim=1,
        )
        * 0.25
    )
    radius = distance * (27.83 / 1.852)
    size = latest[:, 6, None, None].clamp(10, 150)
    wind = latest[:, 2, None, None] / 60
    speed = wind * torch.minimum(radius / size, (size / radius).sqrt())
    core = torch.exp(-distance.square() / 32)
    planes = [
        core,
        -north * speed,
        east * speed,
        core * features[:, 4, None, None],
        core * features[:, 5, None, None],
    ]
    for first in (9, 13, 17):
        radii = latest[:, first : first + 4, None, None]
        extent = (radii * weights).sum(1)
        planes.append(torch.sigmoid((extent - radius) / 14) * (extent > 0))
    return torch.stack(planes, 1).nan_to_num()


def training_images(archive, records, requests, locations):
    """Validate training-only supplemental scenes against the frozen reissues.

    Parameters
    ----------
    archive : mapping
        NOAA image bank with one key per operational snapshot.
    records : pandas.DataFrame
        Observation identifiers indexed by snapshot.
    requests : pandas.DataFrame
        Unique forecast requests ordered like the records.
    locations : numpy.ndarray
        Operational longitudes and latitudes at reissue.

    Returns
    -------
    tuple
        Snapshot indices, acquisition times, storm centers and image planes.
    """
    index = records.index.get_indexer(archive["snapshot"])
    if np.any(index < 0) or len(np.unique(index)) != len(index):
        raise ValueError("Missing or duplicate supplemental scene")
    selected = requests.iloc[index]
    if (
        not selected.storm_temporal_role.eq("fit").all()
        or records.geo.iloc[index].notna().any()
    ):
        raise ValueError("Supplemental scenes may only fill missing training inputs")
    times = [
        pd.DatetimeIndex(pd.to_datetime(values, utc=True, format="mixed"))
        for values in (archive["acquired"], archive["created"], selected.as_of_time)
    ]
    if not ((times[0] <= times[1]) & (times[1] <= times[2])).all():
        raise ValueError("Supplemental image unavailable at issue")
    centers = archive["center"]
    if not np.allclose(centers, locations[index], rtol=0, atol=1e-6):
        raise ValueError("Supplemental center differs from operational fix")
    images = archive["image"]
    if not np.isfinite(images).all():
        raise ValueError("Invalid supplemental image")
    return index, times[0], centers, images


def paired_scans(current, indices, acquired):
    """Require a matching recent image at least 45 minutes after the earlier one.

    Parameters
    ----------
    current : pandas.Series
        Latest eligible acquisition times indexed by snapshot position.
    indices : numpy.ndarray
        Positions of candidate earlier measurements.
    acquired : pandas.DatetimeIndex
        Acquisition times of the earlier measurements in input order.

    Returns
    -------
    numpy.ndarray
        Joint eligibility mask. A missing current image excludes the pair.
    """
    gap = current.reindex(indices).array - acquired
    return gap >= pd.Timedelta(minutes=45)


def cloud_change(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Encode infrared changes only where both frames contain a measurement.

    Parameters
    ----------
    current, previous : torch.Tensor
        Co-moving infrared images, each with seven feature planes and a coverage
        plane. All eight already carry the age-dependent reliability weight.

    Returns
    -------
    torch.Tensor
        Doubled latest-minus-earlier contrast on the joint footprint and the
        shared support. Both terms carry the product of the two reliability weights.
    """
    mask = current[:, 7:8] * previous[:, 7:8]
    delta = current[:, :7] * previous[:, 7:8] - previous[:, :7] * current[:, 7:8]
    return torch.cat((2 * delta, mask), dim=1)


def initial_snapshots(issues: pd.DataFrame) -> np.ndarray:
    """Map each snapshot to observations at the start of its own AIFS run.

    Parameters
    ----------
    issues : pandas.DataFrame
        One row per snapshot, ordered as in the matched observation archive.

    Returns
    -------
    numpy.ndarray
        Initial snapshot positions. Every cycle must begin at zero elapsed time.
    """
    start = issues.anchor_lead_hours.eq(issues.lead_from_as_of_hours)
    if issues.groupby("task_id").storm_id.nunique().ne(1).any():
        raise ValueError("A cycle contains multiple storms")
    cycles = pd.Index(issues.task_id[start])
    if not cycles.is_unique:
        raise ValueError("Ambiguous initial snapshot")
    mapping = cycles.get_indexer(issues.task_id)
    if (mapping < 0).any():
        raise ValueError("Missing initial snapshot")
    parent = np.flatnonzero(start)[mapping]
    times = pd.to_datetime(issues.as_of_time, format="mixed", utc=True)
    elapsed = (times.array - times.array[parent]).total_seconds() / 3600
    expected = issues.anchor_lead_hours - issues.lead_from_as_of_hours
    if (elapsed < 0).any() or not np.allclose(elapsed, expected, rtol=0, atol=1e-5):
        raise ValueError("Snapshot time differs from the AIFS clock")
    return parent


class Observations:
    """Cache issue-specific images and fix features separately from spatial targets.

    Parameters
    ----------
    period : str
        Development or held-out test archive.
    tiles : ForecastTiles
        Forecast index and issue schedule for alignment.
    supplement : bool, optional
        Fill missing training images with separately verified NOAA ABI observations.
    prior_abi : bool, optional
        Include a second NOAA frame at least 45 minutes before each latest scene.
    delays : bool, optional
        Expose training-only revisions from later same-storm observations.
    evolution : bool, optional
        Represent the previous cloud map by its change to the current map.
    hold_initial : bool, optional
        Replay the issue clock while withholding every observation after
        initialisation. Fix and satellite ages still advance normally.
    fixed_age : int, optional
        In a held replay, advance every initial observation to a common
        elapsed time in hours without introducing later measurements.
    """

    # Eight structure planes, two cloud frames, microwave and radar images.
    channels = 8 + 2 * SENSORS["geo"] + SENSORS["pmw"] + SENSORS["sar"]
    features = 48 + (channels - 8) + 2 * 4

    def __init__(
        self,
        period: str,
        tiles: ForecastTiles,
        supplement: bool = False,
        prior_abi: bool = False,
        delays: bool = False,
        evolution: bool = False,
        hold_initial: bool = False,
        fixed_age: int | None = None,
    ):
        """Join observations by snapshot identity and resample in storm coordinates."""
        if fixed_age is not None and (not hold_initial or fixed_age not in (6, 12, 18)):
            raise ValueError("A fixed observation age requires a held six-hourly replay")
        if hold_initial and (supplement or delays):
            raise ValueError("Cannot augment a replay of initial observations")
        if prior_abi and not supplement:
            raise ValueError("A prior training image requires its current counterpart")
        if (supplement or delays) and period != "development":
            raise ValueError("Supplemental images are restricted to training")
        events, _, queries = episode_inputs(period)
        root = tiles.path / "observed"
        records = pd.read_csv(root / "snapshots.csv").set_index("snapshot_id")
        snap = records.index.get_indexer(queries.snapshot_id)
        if np.any(snap < 0):
            raise ValueError("Missing observation snapshot")
        self.index = tiles._tensor(snap)
        representative = queries.reset_index().drop_duplicates("snapshot_id")
        first = representative.set_index("snapshot_id").loc[records.index, "index"].to_numpy()
        with np.load(root / "fixes.npz") as archive:
            if not np.array_equal(records.index, archive["snapshot"]):
                raise ValueError("Fix snapshot order changed")
            latest, step, track = (archive[key] for key in ("latest", "step", "track"))
        with np.load(tiles.source / "predictors.npz") as archive:
            context = archive["context"][first]
        original = latest
        parent = np.arange(len(records))
        self.later = None
        if delays:
            anchor, donor, hours, indices = delayed_pairs(queries.iloc[first], tiles.rows)
            if np.any(step[donor] != 0):
                raise ValueError("Expected a cycle-initial operational fix")
            parent = np.concatenate((parent, donor))
            self.later = tiles._tensor(indices)
            # Keep only the older AIFS state. The new snapshot contributes its
            # operational observations, clock and measured sensor locations.
            extra_context = context[anchor].copy()
            extra_context[:, 97] = hours
            extra_context[:, 102] = context[donor, 102]
            context = np.concatenate((context, extra_context))
            track = np.concatenate((track, track[anchor]))
            latest = latest[parent]
            step = np.concatenate((step, hours // 6))
        if hold_initial:
            parent = initial_snapshots(queries.iloc[first])
            if np.any(step[parent] != 0) or np.any(context[parent, 102] != 0):
                raise ValueError("Expected an initial operational fix at age zero")
            np.testing.assert_array_equal(track, track[parent])
            latest, step = latest[parent], step[parent]
            elapsed = context[:, 97]
            if fixed_age is not None:
                elapsed = np.full_like(elapsed, fixed_age)
            context = context[parent].copy()
            context[:, 97] = elapsed
            context[:, 102] = elapsed
        features = fix_features(track, latest, step, context[:, 102], context)
        self.fix = tiles._tensor(features)
        self.structure = tiles._pack(_fix_planes(tiles._tensor(latest).float(), self.fix))
        origin = pd.to_datetime(queries.as_of_time.iloc[first], utc=True, format="mixed")
        if delays:
            origin = origin.iloc[parent]
        if fixed_age is not None:
            origin = origin.iloc[parent] + pd.Timedelta(hours=fixed_age)
        expanded = records.iloc[parent]
        planes, descriptions = [], []
        for sensor in ("geo", "prior", "pmw", "sar"):
            name = "geo" if sensor == "prior" else sensor
            with np.load(root / f"{name}.npz") as archive:
                lookup = pd.Index(archive["events"]).get_indexer(expanded[sensor])
                present = np.flatnonzero(lookup >= 0)
                selected = lookup[present]
                centers = archive["centers"][selected]
                images = tiles._tensor(archive["images"][selected])
            sensors = expanded[sensor].iloc[present]
            stamp = pd.to_datetime(
                [events[k]["acquisition_end"] for k in sensors], format="mixed", utc=True
            )
            if (sensor == "geo" and supplement) or (sensor == "prior" and prior_abi):
                source = "abi.npz" if sensor == "geo" else "prior-abi.npz"
                with np.load(root / source) as archive:
                    extra, acquired, coordinates, pixels = training_images(
                        archive, records, queries.iloc[first], original[:, :2]
                    )
                order = pd.Index(extra).get_indexer(parent)
                extra = np.flatnonzero(order >= 0)
                keys = order[extra]
                acquired, coordinates, pixels = acquired[keys], coordinates[keys], pixels[keys]
                if sensor == "geo":
                    current_abi = pd.Series(acquired, index=extra)
                else:
                    keep = paired_scans(current_abi, extra, acquired)
                    extra, acquired, coordinates, pixels = (
                        values[keep] for values in (extra, acquired, coordinates, pixels)
                    )
                    if np.intersect1d(present, extra).size:
                        raise ValueError("An original prior image would be overwritten")
                present = np.concatenate((present, extra))
                stamp = stamp.append(acquired)
                centers = np.concatenate((centers, coordinates))
                images = torch.cat((images, tiles._tensor(pixels)))
            ages = (
                pd.DatetimeIndex(origin.iloc[present]) - stamp
            ).total_seconds().to_numpy() / 3600
            if (ages < 0).any():
                raise ValueError("Sensor arrived after issue")
            position = storm_position(track[present], context[present, 97] - ages)
            offset = tiles._tensor(difference(centers, position)).float()
            if images.shape[1:] != (SENSORS[name], SIZE, SIZE):
                raise ValueError("Unexpected sensor geometry")
            decay_hours = {"geo": 3, "pmw": 6, "sar": 9}[name]
            strength = tiles._tensor(np.exp(-ages / decay_hours)).float()
            bank = torch.zeros(
                (len(parent), SENSORS[name], 32, 32), dtype=torch.float16, device=tiles.device
            )
            ids = tiles._tensor(present)
            for block in torch.arange(len(present), device=tiles.device).split(512):
                aligned = align_image(images[block], offset[block])
                bank[ids[block]] = (aligned * strength[block, None, None, None]).half()
            desc = torch.zeros(len(parent), 2, device=tiles.device)
            desc[ids, 0] = strength
            desc[ids, 1] = 1
            planes.append(bank)
            descriptions.extend([desc, bank.mean((2, 3), dtype=torch.float32)])
        if evolution:
            planes[1] = cloud_change(planes[0], planes[1])
        self.satellite = torch.cat(planes, dim=1).contiguous(memory_format=torch.channels_last)
        self.summary = torch.cat(descriptions, dim=1)

    def inputs(
        self, rows: torch.Tensor, mode: str, later: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return matched spatial and scalar updates for the requested comparison.

        Parameters
        ----------
        rows : torch.Tensor
            Query rows, including repeated forecast samples.
        mode : str
            Fixes or observed. Unavailable information is identically zero.
        later : torch.Tensor, optional
            Training-only alternative observation indices or negative for no change.

        Returns
        -------
        tuple
            Observation planes and scalar features with identical architecture
            across comparison arms.
        """
        index = self.index[rows]
        if later is not None:
            index = torch.where(later >= 0, later, index)
        if mode not in ("fixes", "observed"):
            raise ValueError("Unknown observation setting")
        a, b = self.structure[index], self.satellite[index]
        u, v = self.fix[index], self.summary[index]
        if mode != "observed":
            b, v = torch.zeros_like(b), torch.zeros_like(v)
        return torch.cat((a, b), dim=1), torch.cat((u, v), dim=1)
