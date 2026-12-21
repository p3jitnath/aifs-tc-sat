"""Compare paired model responses at identical observation and forecast times."""

import numpy as np
import torch

from ...paths import confine
from ..field_archive import digest
from ..spatial.replay import physical_grid
from .calibration import response, restore_detail
from .features import updated_profile
from .network import Adaptor, Geometry
from .ranks import rank_targets, restore
from .reference import OUT
from .reports import CLOCKS


def load_weights(ensemble, key, device):
    """Check the identity of a frozen model or its normalisation constants.

    Parameters
    ----------
    ensemble : dict
        Model definition and timing rule from training.
    key : dict
        File name and expected SHA-256 digest.
    device : str or torch.device
        Device on which to restore the tensors.

    Returns
    -------
    dict
        Verified tensor dictionary.
    """
    path = confine(OUT / "models" / ensemble["clock"] / key["file"], must_exist=True)
    if digest(path) != key["sha256"]:
        raise ValueError("Changed update weights or normalisation")
    return torch.load(path, map_location=device, weights_only=True)


def _predict(geometry, model, indices, fixes, satellite):
    """Average physical corrections over four orientations of the same forecast."""
    return sum(geometry.predict(model, indices, k, fixes, satellite) for k in range(4)) / 4


def paired_terms(held, updated, fixes, satellite):
    """Separate the fix effect, satellite effect and their interaction.

    Parameters
    ----------
    held, updated : torch.Tensor
        Network increments without and with all new observations.
    fixes, satellite : torch.Tensor
        Increments after enabling only the indicated sensor family.

    Returns
    -------
    torch.Tensor
        Three response maps per field. They sum to updated minus held. A
        suppressed sensor has zero main effect and zero interaction.
    """
    fix = fixes - held
    image = satellite - held
    interaction = (updated - held) - (fix + image)
    return torch.stack([fix, image, interaction], dim=2)


@torch.inference_mode()
def changes(forecasts, state, ensemble, clock, period):
    """Recover observation-only changes with the same network in every arm.

    Parameters
    ----------
    forecasts : Forecasts
        Original run and observations aligned to the requested clock.
    state, ensemble : dict
        Frozen forecast statistics and member identities.
    clock, period : str
        Timing protocol and forecast archive.

    Returns
    -------
    tuple of torch.Tensor
        Prediction retaining initial observations and candidate updates in
        physical units. The archived clock also includes the earlier model's
        fresh-minus-held correction. All clocks share the same fitted weights.
    """
    if clock not in CLOCKS or ensemble["clock"] != "scheduled":
        raise ValueError("Incompatible observation timing rule")
    raw = forecasts.raw
    initial = torch.zeros_like(raw)
    geometry = Geometry(raw, forecasts.control, state["scales"], forecasts.inputs)
    model = Adaptor(geometry.maps.size(1)).to(raw.device, memory_format=torch.channels_last)
    model.eval()
    archived = clock == "archived"
    nterms = 2 if archived else 3
    combined = raw.new_zeros(*raw.shape[:2], nterms, *raw.shape[2:])
    ids = torch.arange(len(raw), device=raw.device)
    for member in ensemble["members"]:
        model.load_state_dict(load_weights(ensemble, member, raw.device))
        blend = member["recipe"]["blend"]
        for rows in ids.split(128):
            held = _predict(geometry, model, rows, 0, 0)
            initial[rows] += held + blend * raw[rows] + (1 - blend) * forecasts.control[rows]
            updated = _predict(geometry, model, rows, 1, 1)
            if archived:
                combined[rows, :, 0] += updated - held
            else:
                fixes = _predict(geometry, model, rows, 1, 0)
                satellite = _predict(geometry, model, rows, 0, 1)
                combined[rows] += paired_terms(held, updated, fixes, satellite)
    combined /= len(ensemble["members"])
    initial /= len(ensemble["members"])
    if archived:
        before = np.load(confine(OUT / period / "previous-held.npy"), mmap_mode="r")
        after = np.load(confine(OUT / period / "previous-fresh.npy"), mmap_mode="r")
        combined[:, :, 1] = torch.tensor(after - before, device=raw.device)
    if not torch.isfinite(combined).all() or not torch.isfinite(initial).all():
        raise ValueError("Nonfinite spatial update")
    return initial, combined


@torch.inference_mode()
def predictions(forecasts, base, terms, state, calibration):
    """Apply identical detail and extremum constraints to every forecast arm.

    Parameters
    ----------
    forecasts : Forecasts
        Forecasts and eligible satellite profiles for estimating peak winds.
    base : torch.Tensor
        Forecast with the original observations retained.
    terms : torch.Tensor
        Uncalibrated paired responses.
    state, calibration : dict
        Fitting-only rank estimates and calibration-only response parameters.

    Returns
    -------
    dict
        Raw, held and fresh maps plus diagnostic forecasts with each response
        separately enabled. No analysis or verification footprint is needed.
    """
    scales = state["scales"]
    targets = rank_targets(forecasts.raw, forecasts.inputs.initial, state["ranks"])

    extended = torch.cat([forecasts.inputs.initial, updated_profile(forecasts.inputs)], 1)
    satellite = rank_targets(forecasts.raw, extended, state["satellite_ranks"])
    coverage = forecasts.inputs.coverage
    available = torch.tensor(
        (coverage.wind | coverage.infrared).to_numpy(), device=base.device
    )
    revised = targets.clone()
    revised[available, 0] = torch.lerp(
        targets[available, 0], satellite[available, 0], state["wind_weight"]
    )

    def apply(change, use_satellite=False):
        """Retain the same processing and physical constraints under each mask."""
        grid = physical_grid(base, change / scales, scales)
        sharp = restore_detail(grid, scales, calibration["detail"])
        adjusted = physical_grid(grid, (sharp - grid) / scales, scales)
        return restore(adjusted, revised if use_satellite else targets)

    total = response(forecasts.frame, terms, calibration)
    output = dict(
        raw=forecasts.raw, held=apply(torch.zeros_like(total)), fresh=apply(total, True)
    )
    labels = (
        ("updates_only", "previous_only") if terms.size(2) == 2 else ("fixes", "satellite")
    )
    for k, label in enumerate(labels):
        enabled = torch.zeros(terms.size(2), device=terms.device)
        enabled[k] = 1
        selected = terms * enabled[None, None, :, None, None]
        output[label] = apply(
            response(forecasts.frame, selected, calibration),
            label in ("updates_only", "satellite"),
        )
    return output
