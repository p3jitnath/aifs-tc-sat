"""Build paired forecast maps without consulting the verifying analysis."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ...paths import confine
from ..spatial.archive import SPATIAL
from ..spatial.rotation import WINDS
from ..spatial.updates import difference
from .alignment import discrepancies
from .reference import OUT
from .reports import operational
from .scenes import scenes


def _motion(fix):
    """Express six hours of movement in quarter-degree longitude and latitude."""
    cells = fix[:, 4:6] * (6 * 1.852 / 27.83)
    cells[:, 0] /= np.cos(np.deg2rad(fix[:, 1]))
    return cells


def departures(fixes, leads, age):
    """Compute changes in position, velocity, intensity and wind radii.

    Parameters
    ----------
    fixes : Fixes
        Original track and eligible operational updates.
    leads, age : numpy.ndarray
        Forecast validity and issue time in hours from the original run.

    Returns
    -------
    tuple of numpy.ndarray
        Eight horizontal vector pairs followed by sixteen scalar features,
        a summary of the original observation and the forecast crop centres.
        The update vector is exactly zero without a new measurement.
    """
    track, initial, current, hours, source = fixes
    start = discrepancies(track, initial, np.zeros_like(hours))
    end = discrepancies(track, current, hours)
    change = end - start
    centre = track[np.arange(len(leads)), (leads / 6).astype(int), :2]
    drift = difference(current[:, :2], initial[:, :2])
    old_motion, new_motion = _motion(initial), _motion(current)
    acceleration = drift - old_motion * hours[:, None] / 6
    remaining = np.maximum(1, (leads - hours)[:, None] / 6)
    vectors = np.column_stack(
        [
            end[:, :4],
            change[:, :4],
            acceleration,
            acceleration / np.maximum(1, hours[:, None] / 6),
            new_motion - old_motion,
            new_motion - difference(centre, current[:, :2]) / remaining,
        ]
    )
    present = hours > 0
    scalars = np.column_stack(
        [
            end[:, 4:6],
            change[:, 4:6],
            (current[:, 2:4] - initial[:, 2:4]) / [15, 10],
            change[:, 10:].reshape(-1, 3, 4).mean(axis=2),
            hours / 6,
            present,
            source == "aircraft",
            end[:, 6:8],
            (age - hours) / 6,
            np.linalg.norm(end[:, :2], axis=1),
        ]
    )
    revision = np.column_stack([vectors.clip(-7, 7), scalars.clip(-5, 5)])
    revision[~present] = 0
    return revision, start.clip(-3, 3), centre


def _wind_neighbours(winds):
    """Interpolate sparsely supported wind departures at three spatial scales."""
    layers = winds.reshape(len(winds), 8, 4, 32, 32)
    mass = layers[:, :, 3]
    uv = layers[:, :, :2].flatten(1, 2)
    output = []
    for width in (3, 7, 15):
        args = dict(kernel_size=width, stride=1, padding=width // 2, count_include_pad=False)
        support = F.avg_pool2d(mass, **args).repeat_interleave(2, dim=1)
        output.append(F.avg_pool2d(uv, **args) / (support + 0.035))
    return torch.cat(output, dim=1).clamp(-3, 3)


def _upstream(spread, raw, translation, latitude, hours):
    """Backtrack wind innovations relative to the forecast motion of the crop.

    Heights are ordered as in the wind retrievals. Partial trajectories allow
    errors to propagate at a fraction of the wind speed, or to remain local
    through the original planes. All velocities come from the original run.
    """
    factor = torch.stack([latitude.deg2rad().cos().reciprocal(), torch.ones_like(latitude)], 1)
    velocity = torch.stack([raw[:, j : j + 2] for j in (15, 10, 5, 0, 20)], 1)
    motion = velocity * (factor * hours[:, None] * 3.6 / 27.83)[:, None, :, None, None]
    motion -= translation[:, None, :, None, None]
    axis = torch.arange(32, device=raw.device) - 15.5
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"))
    profiles = spread.reshape(len(raw), 3, 8, 2, 32, 32)[:, :, [0, 2, 4, 5, 7]]
    profiles = profiles.transpose(1, 2).reshape(-1, 6, 32, 32).float()
    fields = []
    for fraction in (0.3, 0.7):
        source = (xy - fraction * motion).permute(0, 1, 3, 4, 2) / 15.5
        sampled = F.grid_sample(profiles, source.flatten(0, 1), align_corners=True)
        fields.append(sampled.reshape(len(raw), 30, 32, 32))
    return torch.cat(fields, dim=1)


def _weather(fields, mean, std):
    """Preserve vector orientation by using the same wind scale on both axes."""
    normalized = (fields[:, :28] - mean) / std.clamp_min(1e-10)
    for j in WINDS:
        normalized[:, j : j + 2] = fields[:, j : j + 2] / 12
    return normalized.clamp(-4, 4)


def _clouds(fields):
    """Separate cloud fraction, vertical motion, precipitation and sunlight."""
    return torch.cat(
        [
            (fields[:, 51:55] - 0.5) * 2,
            fields[:, 27:28] * 1.8,
            torch.log1p(fields[:, 47:49].clamp_min(0) * 1000) - 1,
            fields[:, 55:56] / 1e7 - 0.5,
        ],
        dim=1,
    )


class Predictors(NamedTuple):
    """Store the forecast maps, rotational symmetries and observation provenance.

    Attributes
    ----------
    maps : torch.Tensor
        The first 32 planes store fixes. Satellite observations extend to
        the exclusive update boundary. Later planes are common to both arms.
    vectors : tuple of int
        Indices of eastward components followed by their northward partners.
    boundary : int
        End of the optional update planes.
    initial : torch.Tensor
        Original forecast and operational features for estimating extrema.
    centres : numpy.ndarray
        Original AIFS longitude and latitude used for area scoring.
    coverage : pandas.DataFrame
        Availability by observation type for each issue.
    """

    maps: torch.Tensor
    vectors: tuple[int, ...]
    boundary: int
    initial: torch.Tensor
    centres: np.ndarray
    coverage: pd.DataFrame


def _scene_indices(frame, period, scheduled):
    """Keep the scene order of the archive, including short training cases."""
    archive, keys, issues = scenes(period, scheduled)
    index = pd.Index(archive.sample_id).get_indexer(frame.sample_id)
    if (index < 0).any() or not np.array_equal(frame.issued, archive.issued.iloc[index]):
        raise ValueError("Forecast and satellite schedules differ")
    return keys[index], issues


def _initial_scenes(frame, period, device):
    """Read the same initial satellite planes in the held and fresh forecasts."""
    archive, keys, _ = scenes(period, False)
    rows = pd.Index(archive.sample_id).get_indexer(frame.sample_id)
    if (rows < 0).any() or not np.array_equal(frame.initial, archive.initial.iloc[rows]):
        raise ValueError("Incompatible initial observations")
    initial = []
    for sensor in ("dmw", "abi"):
        values = np.load(confine(OUT / period / f"{sensor}-initial.npy"), mmap_mode="r")
        initial.append(torch.tensor(values[keys[rows]], device=device, dtype=torch.bfloat16))
    return torch.cat(initial, dim=1)


def profiles(weather, scenes):
    """Summarise radial structure on the original forecast track.

    Parameters
    ----------
    weather : torch.Tensor or None
        Standardised raw fields on the AIFS track or None for satellite only.
    scenes : torch.Tensor
        Wind departures in eight layers followed by thermal imagery.

    Returns
    -------
    torch.Tensor
        Radial, tangential, thermal and optional weather summaries. The
        common rank adjustment calls this only on the initial scenes.
    """
    axis = torch.arange(32, device=scenes.device) - 15.5
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    radius = torch.hypot(x, y)

    def moments(fields, width):
        """Compute the mean and standard deviation in a concentric disc."""
        support = radius <= width
        count = support.sum()
        mean = (fields * support).sum((2, 3)) / count
        power = (fields.square() * support).sum((2, 3)) / count
        return torch.cat([mean, (power - mean.square()).clamp_min(0).sqrt()], 1)

    infrared = scenes[:, 32:].float()[:, [0, 2, 3, 6, 7, 8, 9, 13, 15]]
    u, v, _, weight = scenes[:, :32].float().reshape(-1, 8, 4, 32, 32).unbind(2)
    mass = weight.sum((2, 3)).clamp_min(0.1)
    radial = (u * x + v * y) / radius.clamp_min(1)
    tangent = (v * x - u * y) / radius.clamp_min(1)
    return torch.cat(
        [
            *(moments(infrared, d) for d in (4, 9, 30)),
            torch.log1p(mass),
            radial.sum((2, 3)) / mass,
            tangent.sum((2, 3)) / mass,
            (u.square() + v.square()).sum((2, 3)) / mass,
            *(moments(weather.float(), d) for d in (4, 12) if weather is not None),
        ],
        1,
    )


def updated_profile(inputs):
    """Extract only the wind and thermal summaries from a new GOES scene.

    Parameters
    ----------
    inputs : Predictors
        Maps assembled by build, with or without the earlier thermal scan.

    Returns
    -------
    torch.Tensor
        Summaries of the observed wind departures and current cloud pattern.
    """
    # Wind departures precede their interpolated and advected versions.
    scene = torch.cat([inputs.maps[:, 32:64], inputs.maps[:, 172:188]], 1)
    return profiles(None, scene)


def build(frame, period, clock, raw, mean, std, history=False):
    """Align observations, forecast context and the original trajectory.

    Parameters
    ----------
    frame : pandas.DataFrame
        Selected rows from update_cases in map order.
    period, clock : str
        Forecast archive and observation availability rule.
    raw : torch.Tensor
        Uncorrected 28-channel AIFS forecast at verification time.
    mean, std : torch.Tensor
        Field statistics estimated exclusively on fitting cyclones.
    history : bool, optional
        Include the earlier infrared scan and changes over the last hour.

    Returns
    -------
    Predictors
        Spatial inputs shared by all network members.
    """
    scheduled = clock != "archived"
    keys, issues = _scene_indices(frame, period, scheduled)
    folder = OUT / period / "scheduled" if scheduled else OUT / period
    device = raw.device
    indices = torch.as_tensor(keys, device=device)
    age = frame.age.to_numpy()
    leads = frame.anchor_lead_hours.to_numpy()
    fixes = operational(frame, period, clock)
    updates, start, centres = departures(fixes, leads, age)

    def tensor(array):
        """Convert a numeric array to the same device as the forecast."""
        return torch.tensor(array, dtype=torch.float32, device=device)

    def load(name):
        """Load the issue archive once, before indexing forecasts that share a scene."""
        values = np.load(confine(folder / name), mmap_mode="r")
        if len(values) != len(issues):
            raise ValueError("Unexpected scene count")
        return torch.tensor(values, device=device, dtype=torch.bfloat16)

    parts, vectors = [], []

    def add(values, pairs=()):
        """Append a block with its own local vector indices."""
        offset = sum(x.shape[1] for x in parts)
        vectors.extend(offset + j for j in pairs)
        if values.ndim == 2:
            values = values[:, :, None, None]
        parts.append(values.bfloat16().expand(len(frame), -1, 32, 32))

    add(tensor(updates), range(0, 16, 2))
    winds = load("dmw-update.npy")
    add(winds[indices], range(0, 32, 4))
    spread = torch.cat([_wind_neighbours(v.float()).bfloat16() for v in winds.split(256)])
    add(spread[indices], range(0, 48, 2))
    step = issues.step.to_numpy()[keys]
    origin = fixes.track[np.arange(len(frame)), step, :2]
    translation = tensor(difference(centres, origin))
    latitude = tensor(centres[:, 1])
    hours = tensor(leads - 6 * step)
    advected = []
    for rows in torch.arange(len(frame), device=device).split(96):
        planes = _upstream(
            spread[indices[rows]], raw[rows], translation[rows], latitude[rows], hours[rows]
        )
        advected.append(planes.bfloat16())
    add(torch.cat(advected), range(0, 60, 2))
    del advected, spread
    infrared = load("abi-update.npy")[indices]
    available = infrared[:, 9].float().mean((1, 2)) > 0.1
    add(infrared * available[:, None, None, None])
    prior = torch.zeros_like(available)
    if history:
        previous = load("abi-prior.npy")[indices]
        prior = previous[:, 9].float().mean((1, 2)) > 0.1
        add(previous * prior[:, None, None, None])
        add((infrared - previous) * (available & prior)[:, None, None, None])
    # Align the observation block to eight channels for mixed precision.
    add(raw.new_zeros(1, 4))
    boundary = sum(x.shape[1] for x in parts)

    # This is the earlier lead of the original AIFS run, aligned to the storm.
    middle = issues.middle.to_numpy()
    field = np.load(confine(SPATIAL / period / "current.npy"), mmap_mode="r")
    interim = tensor(field[middle.clip(min=0)])
    complete = tensor(middle >= 0)[:, None, None, None]
    add((_weather(interim, mean, std) * complete)[indices], WINDS)
    add((_clouds(interim) * complete)[indices])
    weather = _weather(raw, mean, std).bfloat16()
    add(weather, WINDS)
    axis = (torch.arange(32, device=device) - 15.5) / 10
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"))[None]
    add(xy, [0])
    radius = xy.square().sum(1, keepdim=True)
    add(torch.cat([torch.exp(-2 * radius), torch.exp(-9 * radius)], dim=1))
    add(
        tensor(
            np.column_stack(
                [
                    leads / 24,
                    age / 18,
                    (leads - age) / 18,
                    issues.step.to_numpy()[keys] / 3,
                ]
            )
        )
    )
    radii = start[:, 10:].reshape(-1, 3, 4).mean(2)
    cyclone = (fixes.track[:, 0, 1:] - [20, 60, 990]) / [15, 35, 25]
    add(tensor(np.column_stack([start[:, :10], radii, cyclone])), (0, 2, 8))
    initial_scenes = _initial_scenes(frame, period, device)
    add(initial_scenes, range(0, 32, 4))
    maps = torch.cat(parts, dim=1).contiguous(memory_format=torch.channels_last)
    if not torch.isfinite(maps).all():
        raise ValueError("Invalid observation input")
    coverage = pd.DataFrame(
        dict(
            fix=fixes.hours > 0,
            source=fixes.source,
            wind=(winds[:, 3::4].sum((1, 2, 3))[indices] > 0).cpu().numpy(),
            infrared=available.cpu().numpy(),
            previous=prior.cpu().numpy(),
        )
    )
    initial = tensor(np.column_stack([leads / 6, fixes.track[:, 0, 1:], start]))
    pressure = torch.stack([raw[:, 22].amin((1, 2)), raw[:, 22].mean((1, 2))], 1) / 100
    initial = torch.cat([initial, profiles(weather, initial_scenes), pressure], 1)
    return Predictors(maps, tuple(vectors), boundary, initial, centres, coverage)
