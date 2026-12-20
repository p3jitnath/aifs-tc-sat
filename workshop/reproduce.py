"""Recompute the 2023 table, paired differences and lead-bin intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SYSTEMS = {"aifs_tc": "baseline", "fix_only": "fix_only", "full": "full"}
METRICS = {
    "wind_mae_kt": "wind_mae",
    "pressure_mae_hpa": "pressure_mae",
    "ri_brier": "brier",
    "ri_positive_wind_mae_kt": "ri_positive_wind_mae",
}
LEADS = ("6-12", "12-18", "18-24")


def checked_file(path: Path, expected: str) -> Path:
    """Check the original bytes before deriving any scores.

    Parameters
    ----------
    path : pathlib.Path
        Archived input file.
    expected : str
        SHA-256 digest recorded by the evaluation.

    Returns
    -------
    pathlib.Path
        Verified input path.
    """
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected source digest for {path}")
    return path


def score_archive(outputs: Path, sources: dict) -> pd.DataFrame:
    """Rebuild the shareable storm summaries from the archived held-out forecasts.

    Parameters
    ----------
    outputs : pathlib.Path
        Archive root containing model, replay and evaluation outputs.
    sources : dict
        Input hashes from the audited result snapshot.

    Returns
    -------
    pandas.DataFrame
        One row per cyclone and lead group with storm means and coverage.
    """
    from aifs_tcint.evaluation.updater_evaluation import _storm_scores

    baseline_report = checked_file(
        outputs / "baseline-evaluation/2023-unified-v1/diagnostics.json",
        sources["baseline_diagnostics_sha256"],
    )
    checked_file(
        outputs / "updater-evaluation/2023-unified-seed42-v1/diagnostics.json",
        sources["updater_diagnostics_sha256"],
    )
    baseline_source = json.loads(baseline_report.read_text())["sources"]
    baseline = pd.read_csv(
        checked_file(
            outputs / "baseline-models/2023-unified-oof-v1/predictions.csv",
            baseline_source["predictions_sha256"],
        )
    )
    forecasts = pd.read_csv(
        checked_file(
            outputs / "updater-replay/2023-unified-seed42-v1/predictions.csv",
            sources["updater_predictions_sha256"],
        )
    )
    if forecasts.duplicated(["snapshot_id", "sample_id", "outer_fold"]).any():
        raise ValueError("Duplicate verification query")
    satellite = ["geo_event_count", "pmw_event_count", "sar_event_count"]
    forecasts["has_satellite"] = forecasts[satellite].sum(axis=1).gt(0)
    bins = pd.cut(
        forecasts.lead_from_as_of_hours, [6, 12, 18, 24], labels=LEADS, include_lowest=True
    )
    summaries = []
    for label, group in [("overall", forecasts), *forecasts.groupby(bins, observed=True)]:
        scores = _storm_scores(group).set_index("storm_id")
        scores["lead"] = label
        scores["queries"] = group.groupby("storm_id").size()
        scores["satellite_queries"] = group.groupby("storm_id").has_satellite.sum()
        if label == "overall":
            scores["anchors"] = baseline.groupby("storm_id").size()
            selected = baseline[baseline.lead_hours.between(6, 24)]
            scores["scored_anchors"] = selected.groupby("storm_id").size()
            for method in ("raw_aifs", "blend"):
                error = (selected[f"{method}_wind_kt"] - selected.observed_wind_kt).abs()
                scores[method] = error.groupby(selected.storm_id).mean()
        summaries.append(scores.reset_index())
    return pd.concat(summaries, ignore_index=True)


def intervals(scores: pd.DataFrame, columns: list[str], seed: int) -> np.ndarray:
    """Draw complete storms with replacement in the original fold and basin strata.

    Parameters
    ----------
    scores : pandas.DataFrame
        One row per storm with a consecutive zero-based index.
    columns : list of str
        Scores to resample together. Undefined RI errors are excluded.
    seed : int
        NumPy random seed used in the paper.

    Returns
    -------
    numpy.ndarray
        Percentile endpoints with shape (number of metrics, 2).
    """
    groups = scores.groupby(["outer_fold", "basin"], sort=True)
    strata = [group.index.to_numpy() for _, group in groups]
    rng = np.random.default_rng(seed)
    draws = np.array(
        [np.concatenate([rng.choice(ids, len(ids)) for ids in strata]) for _ in range(10_000)]
    )
    sampled = scores[columns].to_numpy()[draws]
    valid = np.isfinite(sampled).sum(axis=1)
    means = np.full(valid.shape, np.nan)
    np.divide(np.nansum(sampled, axis=1), valid, out=means, where=valid > 0)
    return np.nanquantile(means, [0.025, 0.975], axis=0).T


def verify(scores: pd.DataFrame, reference: dict) -> None:
    """Compare every estimate and interval at the precision stored with the paper.

    Parameters
    ----------
    scores : pandas.DataFrame
        Released or regenerated per-storm scores.
    reference : dict
        Audited population, protocol, means and bootstrap intervals.

    Raises
    ------
    AssertionError
        If a count, estimate or confidence limit differs from the snapshot.
    """
    protocol_file = checked_file(
        DATA / "protocol.json", reference["sources"]["fold_protocol_sha256"]
    )
    protocol = json.loads(protocol_file.read_text())
    folds = {row["storm_id"]: row["outer_fold"] for row in protocol["rows"]}
    if not scores.storm_id.map(folds).eq(scores.outer_fold).all():
        raise ValueError("Storm and outer fold disagree with the released protocol")
    if scores.duplicated(["lead", "storm_id"]).any():
        raise ValueError("Repeated storm within a lead bin")
    overall = scores.loc[scores.lead == "overall"].reset_index(drop=True)
    population = reference["population"]
    np.testing.assert_equal(
        [
            len(overall),
            overall.queries.sum(),
            overall.ri_positive_wind_mae_full.count(),
            protocol["counts"]["patch_tasks"],
            overall.anchors.sum(),
            overall.scored_anchors.sum(),
        ],
        [
            population["storms"],
            population["matched_forecasts"],
            population["ri_positive_storms"],
            population["forecast_tasks"],
            reference["anchor_construction"]["predictions"],
            932,
        ],
    )
    np.testing.assert_allclose(
        overall.satellite_queries.sum() / overall.queries.sum(),
        population["satellite_event_fraction"],
        atol=5.1e-11,
        rtol=0,
    )
    for column, key in (
        ("raw_aifs", "raw_aifs_wind_mae_kt"),
        ("blend", "clean_room_aifs_tc_wind_mae_kt"),
    ):
        np.testing.assert_equal(
            round(overall[column].mean(), 3), reference["anchor_construction"][key]
        )
    print(
        f"6–24 h anchor MAE    Raw AIFS {overall.raw_aifs.mean():.3f} kt    "
        f"AIFS-TC {overall.blend.mean():.3f} kt"
    )

    for index, label in enumerate(("overall", *LEADS)):
        subset = scores.loc[scores.lead == label].reset_index(drop=True)
        if index:
            np.testing.assert_equal(
                subset.queries.sum(), reference["by_lead_hours"][label]["rows"]
            )
        metrics = (
            METRICS
            if not index
            else {"wind_mae_kt": "wind_mae", "ri_wind_mae_kt": "ri_positive_wind_mae"}
        )
        series = [
            (system, key, f"{metric}_{method}")
            for system, method in SYSTEMS.items()
            for key, metric in metrics.items()
        ]
        columns = [column for _, _, column in series]
        bounds = intervals(subset, columns, 20260900 + index if index else 20260804)
        print(f"\n{label}    {subset.queries.sum():,} matched queries")
        for (system, key, column), interval in zip(series, bounds, strict=True):
            if index:
                estimate = reference["by_lead_hours"][label][f"{system}_{key}"]
                limits = reference["by_lead_ci_95"][label][f"{system}_{key}"]
            else:
                estimate = reference["overall"][system][key]
                limits = reference["overall_ci_95"][system][key]
            mean = subset[column].mean()
            np.testing.assert_allclose(
                [mean, *interval],
                [estimate, *limits],
                rtol=0,
                atol=5.1e-11,
                err_msg=f"{label} {column}",
            )
            digits = 4 if key == "ri_brier" else 3
            print(
                f"{system:9} {key:25} {mean:.{digits}f} "
                f"[{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"
            )

    for metric in METRICS.values():
        overall[metric] = overall[f"{metric}_full"] - overall[f"{metric}_fix_only"]
    paired = intervals(overall, list(METRICS.values()), reference["training_seed"])
    print("\nFull minus fix-only")
    for (key, metric), limits in zip(METRICS.items(), paired, strict=True):
        mean = overall[metric].mean()
        np.testing.assert_allclose(
            [mean, *limits], reference["full_minus_fix_only"][key], rtol=0, atol=5.1e-11
        )
        print(f"{key:25} {mean:.4f} [{limits[0]:.4f}, {limits[1]:.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs",
        type=Path,
        help="Recalculate storm scores from the original output archive",
    )
    args = parser.parse_args()
    reference = json.loads((DATA / "audited_results.json").read_text())
    compiled = pd.read_csv(
        DATA / "storm_scores.csv",
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
    if args.outputs:
        rebuilt = score_archive(args.outputs, reference["sources"])
        pd.testing.assert_frame_equal(compiled, rebuilt, check_exact=True)
    verify(compiled, reference)
    print("\nAll estimates and intervals agree with the audited snapshot.")
