"""Fit an independent, low-capacity control for cyclone intensity and RI."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ..paths import confine
from .field_archive import ROOT


def features(period: str, role: str):
    """Build storm-relative trajectory descriptors without verification data.

    Parameters
    ----------
    period, role : str
        Archive partition and required storm role.

    Returns
    -------
    tuple
        Query identifiers, feature matrix and latest operational intensity.
    """
    base = confine(ROOT / period, must_exist=True)
    queries = pd.read_csv(base / "queries.csv")
    frame = queries[queries.storm_temporal_role == role].copy()
    if frame.empty:
        raise ValueError("Absent cohort")
    with np.load(base / "predictors.npz") as inputs:
        indices = inputs["initial_index"][frame.sample_index]
        context = inputs["context"][frame.index]
        persistence = inputs["persistence"][frame.index]
    trajectory = np.load(base / "trajectory.npy")
    valid = trajectory[indices, frame.anchor_lead_hours.astype(int) // 6]
    start = trajectory[indices, 0]
    end = trajectory[indices, -1]
    x = np.column_stack(
        (
            context[:, :16],
            context[:, 96:111],
            context[:, 309:],
            valid,
            valid - start,
            end,
            end - valid,
            trajectory[indices].mean(1),
            context[:, 16:96],
        )
    )
    return frame, x, persistence


def predict(period: str, leaves: int) -> None:
    """Fit shallow boosted trees with one unit of weight per distinct forecast.

    Parameters
    ----------
    period : str
        Evaluate calibration or held-out test data after training on 2016–2022.
    leaves : int
        Maximum leaves per tree.
    """
    train, x, reference = features("development", "fit")
    role = "calibration" if period == "development" else "test"
    frame, z, initial = features(period, role)
    if set(train.storm_id) & set(frame.storm_id):
        raise ValueError("Overlapping storms")
    # Duplicate forecast revisions share the statistical weight of one forecast.
    weights = 1 / train.groupby("sample_id").sample_id.transform("size").to_numpy()
    cfg = dict(
        max_iter=150,
        learning_rate=0.075,
        max_leaf_nodes=leaves,
        min_samples_leaf=60,
        l2_regularization=5.0,
        early_stopping=False,
        max_features=0.5,
        random_state=42,
    )
    for j, (name, target) in enumerate(
        (("wind", "target_wind_kt"), ("pressure", "target_pressure_hpa"))
    ):
        model = HistGradientBoostingRegressor(**cfg)
        model.fit(x, train[target].to_numpy() - reference[:, j], sample_weight=weights)
        frame[name] = initial[:, j] + model.predict(z)
        print(name, flush=True)
    mask = train.ri_label.notna().to_numpy()
    classifier = HistGradientBoostingClassifier(**cfg)
    classifier.fit(x[mask], train.ri_label[mask], sample_weight=weights[mask])
    frame["ri"] = classifier.predict_proba(z)[:, 1]
    out = confine(ROOT / "replay" / period / f"tree{leaves}")
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("development", "test"))
    parser.add_argument("--leaves", type=int, default=9)
    args = parser.parse_args()
    predict(args.period, args.leaves)
