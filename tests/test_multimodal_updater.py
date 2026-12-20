"""Tests for the causal intermittent multimodal updater boundary."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.updater.multimodal_updater import CausalMultimodalUpdater, UpdaterEvent

AS_OF = datetime(2023, 8, 1, 6, tzinfo=UTC)


def _event(event_id: str, modality: str, hours_old: int) -> UpdaterEvent:
    """Construct an observation for the requested replay checkpoint."""
    channels = {"geo": 16, "pmw": 4, "sar": 1}[modality]
    values = np.ones((channels, 16, 16), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    acquisition = AS_OF - timedelta(hours=hours_old)
    return UpdaterEvent(event_id, modality, acquisition, acquisition, values, mask)


def _fix_event() -> UpdaterEvent:
    """Prepare the fix event fixture."""
    values = np.array([50.0, 990.0, 20.0, -60.0], dtype=np.float32).reshape(4, 1, 1)
    mask = np.ones_like(values, dtype=bool)
    acquisition = AS_OF - timedelta(hours=1)
    return UpdaterEvent("fix", "fix", acquisition, acquisition, values, mask)


def _baseline() -> dict:
    """Prepare the baseline fixture."""
    return {
        "lead_hours": np.array([6.0, 12.0, 24.0], dtype=np.float32),
        "baseline_wind_kt": np.array([50.0, 55.0, 65.0], dtype=np.float32),
        "baseline_pressure_hpa": np.array([995.0, 990.0, 980.0], dtype=np.float32),
        "baseline_ri_probability": np.array([0.1, 0.2, 0.4], dtype=np.float32),
    }


def test_empty_event_set_returns_baseline_exactly():
    """Check empty event set returns baseline exactly."""
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4).eval()
    baseline = _baseline()

    prediction = model.predict(events=[], as_of_time=AS_OF, **baseline)

    np.testing.assert_array_equal(prediction["wind_kt"], baseline["baseline_wind_kt"])
    np.testing.assert_array_equal(
        prediction["pressure_hpa"], baseline["baseline_pressure_hpa"]
    )
    np.testing.assert_array_equal(
        prediction["ri_probability"], baseline["baseline_ri_probability"]
    )


def test_transformer_disables_incompatible_nested_tensor_optimisation():
    """Check transformer disables incompatible nested tensor optimisation."""
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4)

    assert model.event_set_encoder.enable_nested_tensor is False


def test_duplicate_and_reordered_events_produce_identical_forecast():
    """Check duplicate and reordered events produce identical forecast."""
    torch.random.default_generator.manual_seed(3)
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4).eval()
    geo = _event("geo", "geo", 1)
    pmw = _event("pmw", "pmw", 2)

    first = model.predict(events=[geo, pmw], as_of_time=AS_OF, **_baseline())
    second = model.predict(events=[pmw, geo, geo], as_of_time=AS_OF, **_baseline())

    for field in ("wind_kt", "pressure_hpa", "ri_probability"):
        np.testing.assert_array_equal(first[field], second[field])


def test_future_event_is_rejected_before_encoding():
    """Check future event is rejected before encoding."""
    future = _event("future", "sar", -1)
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4).eval()

    with pytest.raises(PreprocessingError, match="future event"):
        model.predict(events=[future], as_of_time=AS_OF, **_baseline())


def test_forward_residual_is_differentiable_for_training():
    """Check forward residual is differentiable for training."""
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4)
    query = torch.ones((2, 4), dtype=torch.float32)

    residual = model([_event("sar", "sar", 1)], AS_OF, query)
    residual.sum().backward()

    assert residual.shape == (2, 3)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_fix_and_quality_masked_satellite_events_produce_finite_predictions():
    """Check fix and quality masked satellite events produce finite predictions."""
    model = CausalMultimodalUpdater(embedding_dim=32, attention_heads=4).eval()
    sar = _event("sar", "sar", 1)
    masked_sar = UpdaterEvent(
        sar.event_id,
        sar.modality,
        sar.acquisition_end,
        sar.available_at,
        sar.values * 0.0,
        sar.mask & False,
    )

    prediction = model.predict(
        events=[_fix_event(), masked_sar], as_of_time=AS_OF, **_baseline()
    )

    assert all(np.isfinite(values).all() for values in prediction.values())
