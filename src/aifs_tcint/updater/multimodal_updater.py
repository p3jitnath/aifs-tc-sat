"""Causal set-based residual updater for intermittent satellite events."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import torch
from torch import nn

from ..data.preprocessing import PreprocessingError

MODALITY_CHANNELS = {"fix": 4, "geo": 16, "pmw": 4, "sar": 1}


def _utc(value: datetime, label: str) -> datetime:
    """Represent a time in UTC before comparing observations."""
    if value.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class UpdaterEvent:
    """One crop and timing record available to an updater issuance."""

    event_id: str
    modality: str
    acquisition_end: datetime
    available_at: datetime
    values: np.ndarray
    mask: np.ndarray

    def __post_init__(self) -> None:
        """Normalize times and validate event arrays."""
        if not self.event_id or self.modality not in MODALITY_CHANNELS:
            raise PreprocessingError("updater event identity or modality is invalid")
        acquisition = _utc(self.acquisition_end, "event acquisition end")
        available = _utc(self.available_at, "event availability")
        if available < acquisition:
            raise PreprocessingError("updater event is available before acquisition")
        values = np.asarray(self.values, dtype=np.float32)
        mask = np.asarray(self.mask, dtype=bool)
        expected_channels = MODALITY_CHANNELS[self.modality]
        if (
            values.ndim != 3
            or values.shape != mask.shape
            or values.shape[0] != expected_channels
            or not np.isfinite(values).all()
        ):
            raise PreprocessingError("updater event crop is invalid")
        if self.modality == "fix" and values.shape[1:] != (1, 1):
            raise PreprocessingError("fix event must contain four scalar values")
        if np.any(values[~mask] != 0.0):
            raise PreprocessingError("masked updater pixels must be zero")
        object.__setattr__(self, "acquisition_end", acquisition)
        object.__setattr__(self, "available_at", available)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "mask", mask)


def canonical_event_set(
    events: list[UpdaterEvent], *, storm_as_of: datetime
) -> tuple[UpdaterEvent, ...]:
    """Reject future events, deduplicate identical IDs, and sort deterministically."""
    as_of = _utc(storm_as_of, "updater as-of time")
    by_id: dict[str, UpdaterEvent] = {}
    for event in events:
        if event.available_at > as_of or event.acquisition_end > as_of:
            raise PreprocessingError("future event cannot enter an updater issuance")
        previous = by_id.get(event.event_id)
        if previous is not None and (
            previous.modality != event.modality
            or previous.acquisition_end != event.acquisition_end
            or previous.available_at != event.available_at
            or not np.array_equal(previous.values, event.values)
            or not np.array_equal(previous.mask, event.mask)
        ):
            raise PreprocessingError("conflicting duplicate updater event")
        by_id[event.event_id] = event
    return tuple(by_id[event_id] for event_id in sorted(by_id))


class SpatialEventEncoder(nn.Module):
    """Modality-specific masked spatial encoder."""

    def __init__(self, channels: int, embedding_dim: int) -> None:
        """Initialize the instance with its configured inputs."""
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(channels * 2, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            DeterministicPool4x4(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, embedding_dim),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the embedding of the masked inputs, including channel availability."""
        return self.network(torch.cat((values * mask, mask), dim=1))


class DeterministicPool4x4(nn.Module):
    """Adaptive-equivalent pooling for dimensions evenly divisible by four."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Average disjoint spatial blocks to produce a four-by-four feature grid."""
        height, width = values.shape[-2:]
        if height < 4 or width < 4 or height % 4 or width % 4:
            raise PreprocessingError("spatial encoder output cannot be pooled to 4x4")
        return nn.functional.avg_pool2d(
            values,
            kernel_size=(height // 4, width // 4),
            stride=(height // 4, width // 4),
        )


class ScalarEventEncoder(nn.Module):
    """Encode normalized fix scalars and their availability masks."""

    def __init__(self, channels: int, embedding_dim: int) -> None:
        """Initialize the instance with its configured inputs."""
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(channels * 2, 32),
            nn.GELU(),
            nn.Linear(32, embedding_dim),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the embedding of the masked inputs, including channel availability."""
        features = torch.cat((values * mask, mask), dim=1).flatten(start_dim=1)
        return self.network(features)


class CausalMultimodalUpdater(nn.Module):
    """Encode an irregular event set and correct a frozen baseline trajectory."""

    def __init__(self, embedding_dim: int = 128, attention_heads: int = 4) -> None:
        """Initialize the instance with its configured inputs."""
        super().__init__()
        if embedding_dim % attention_heads:
            raise ValueError("embedding dimension must be divisible by attention heads")
        self.embedding_dim = embedding_dim
        self.encoders = nn.ModuleDict(
            {
                modality: (
                    ScalarEventEncoder(channels, embedding_dim)
                    if modality == "fix"
                    else SpatialEventEncoder(channels, embedding_dim)
                )
                for modality, channels in MODALITY_CHANNELS.items()
            }
        )
        self.modality_embedding = nn.Embedding(len(MODALITY_CHANNELS), embedding_dim)
        self.time_projection = nn.Sequential(nn.Linear(3, embedding_dim), nn.GELU())
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=attention_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_set_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.query_projection = nn.Sequential(
            nn.Linear(4, embedding_dim), nn.GELU(), nn.Linear(embedding_dim, embedding_dim)
        )
        self.cross_attention = nn.MultiheadAttention(
            embedding_dim, attention_heads, dropout=0.0, batch_first=True
        )
        self.residual_head = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

    def _event_tokens(self, events: tuple[UpdaterEvent, ...], as_of: datetime) -> torch.Tensor:
        """Encode the available events for attention over the observation set."""
        device = next(self.parameters()).device
        tokens: list[torch.Tensor | None] = [None] * len(events)
        for modality, modality_index in zip(
            MODALITY_CHANNELS, range(len(MODALITY_CHANNELS)), strict=True
        ):
            selected = [
                (index, event)
                for index, event in enumerate(events)
                if event.modality == modality
            ]
            if not selected:
                continue
            values = torch.from_numpy(np.stack([event.values for _, event in selected])).to(
                device=device
            )
            masks = torch.from_numpy(
                np.stack([event.mask for _, event in selected]).astype(np.float32)
            ).to(device=device)
            encoded = self.encoders[modality](values, masks)
            modality_tokens = self.modality_embedding(
                torch.full((len(selected),), modality_index, device=device)
            )
            timing = torch.tensor(
                [
                    [
                        math.log1p((as_of - event.acquisition_end).total_seconds() / 3600.0),
                        math.log1p((as_of - event.available_at).total_seconds() / 3600.0),
                        float(event.mask.mean()),
                    ]
                    for _, event in selected
                ],
                dtype=torch.float32,
                device=device,
            )
            encoded = encoded + modality_tokens + self.time_projection(timing)
            for offset, (index, _) in enumerate(selected):
                tokens[index] = encoded[offset]
        if any(token is None for token in tokens):
            raise PreprocessingError("updater event modality was not encoded")
        return torch.stack([token for token in tokens if token is not None])

    def forward(
        self,
        events: list[UpdaterEvent],
        as_of_time: datetime,
        query_values: torch.Tensor,
    ) -> torch.Tensor:
        """Return differentiable wind, pressure, and RI-logit residuals."""
        as_of = _utc(as_of_time, "updater as-of time")
        canonical = canonical_event_set(events, storm_as_of=as_of)
        if query_values.ndim != 2 or query_values.shape[1] != 4:
            raise PreprocessingError("updater query tensor must have shape (lead, 4)")
        model_device = next(self.parameters()).device
        query_values = query_values.to(device=model_device)
        if not canonical:
            return torch.zeros(
                (query_values.shape[0], 3),
                dtype=query_values.dtype,
                device=query_values.device,
            )
        tokens = self._event_tokens(canonical, as_of)[None]
        memory = self.event_set_encoder(tokens)
        queries = self.query_projection(query_values)[None]
        attended, _ = self.cross_attention(queries, memory, memory, need_weights=False)
        return self.residual_head(attended + queries)[0]

    def predict(
        self,
        *,
        events: list[UpdaterEvent],
        as_of_time: datetime,
        lead_hours: np.ndarray,
        baseline_wind_kt: np.ndarray,
        baseline_pressure_hpa: np.ndarray,
        baseline_ri_probability: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Recompute corrections from the baseline and complete available event set."""
        as_of = _utc(as_of_time, "updater as-of time")
        canonical = canonical_event_set(events, storm_as_of=as_of)
        leads = np.asarray(lead_hours, dtype=np.float32)
        wind = np.asarray(baseline_wind_kt, dtype=np.float32)
        pressure = np.asarray(baseline_pressure_hpa, dtype=np.float32)
        ri_probability = np.asarray(baseline_ri_probability, dtype=np.float32)
        if (
            leads.ndim != 1
            or wind.shape != leads.shape
            or pressure.shape != leads.shape
            or ri_probability.shape != leads.shape
            or not np.isfinite(leads).all()
            or not np.isfinite(wind).all()
            or not np.isfinite(pressure).all()
            or not np.isfinite(ri_probability).all()
            or np.any(leads < 6.0)
            or np.any((ri_probability < 0.0) | (ri_probability > 1.0))
        ):
            raise PreprocessingError("updater baseline trajectory is invalid")
        if not canonical:
            return {
                "wind_kt": wind.copy(),
                "pressure_hpa": pressure.copy(),
                "ri_probability": ri_probability.copy(),
                "wind_residual_kt": np.zeros_like(wind),
                "pressure_residual_hpa": np.zeros_like(pressure),
                "ri_logit_residual": np.zeros_like(ri_probability),
            }
        clipped_probability = np.clip(ri_probability, 1e-6, 1.0 - 1e-6)
        baseline_logit = np.log(clipped_probability / (1.0 - clipped_probability))
        query_values = np.stack(
            (leads / 24.0, wind / 200.0, pressure / 1000.0, baseline_logit / 8.0), axis=1
        )
        device = next(self.parameters()).device
        residual = self.forward(
            list(canonical), as_of, torch.from_numpy(query_values).to(device=device)
        )
        residual_values = residual.detach().cpu().numpy()
        corrected_wind = np.clip(wind + residual_values[:, 0], 5.0, 200.0)
        corrected_pressure = np.clip(pressure + residual_values[:, 1], 850.0, 1025.0)
        corrected_probability = (
            torch.sigmoid(torch.from_numpy(baseline_logit).to(device=device) + residual[:, 2])
            .detach()
            .cpu()
            .numpy()
        )
        return {
            "wind_kt": corrected_wind,
            "pressure_hpa": corrected_pressure,
            "ri_probability": corrected_probability,
            "wind_residual_kt": residual_values[:, 0],
            "pressure_residual_hpa": residual_values[:, 1],
            "ri_logit_residual": residual_values[:, 2],
        }


__all__ = [
    "CausalMultimodalUpdater",
    "MODALITY_CHANNELS",
    "UpdaterEvent",
    "canonical_event_set",
]
