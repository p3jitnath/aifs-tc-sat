"""Collect the matched reissue results and check repeated forecast valid times."""

import json

import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import digest
from .common_grid import common_grid
from .experiment import FREEZE, write_record
from .reference import OUT
from .scores import ARMS, paired


def _read(path):
    """Read a result generated inside this experiment."""
    return json.loads(confine(path, must_exist=True).read_text())


def _sensitivity(root, metrics):
    """Score each year and give each valid time equal weight within a cyclone."""
    errors = root / "errors.npz"
    table = root / "probabilities.csv"
    for path, key in ((errors, "audit_sha256"), (table, "probabilities_sha256")):
        if digest(confine(path)) != metrics[key]:
            raise ValueError("Changed replay archive")
    ids = pd.read_csv(table, usecols=["sample_id", "storm_id", "valid_time"])
    with np.load(confine(errors)) as audit:
        for key in ("sample_id", "storm_id"):
            np.testing.assert_array_equal(ids[key], audit[key])
        scale = audit["scales"] ** 2
        scores = np.column_stack([(audit[k] / scale).mean(1) for k in ARMS])
    if paired(ids, scores) != metrics["full_grid"]:
        raise ValueError("Archived errors do not reproduce the aggregate score")
    years = pd.to_datetime(ids.valid_time, utc=True).dt.year
    annual = {str(int(y)): paired(ids, scores, years == y) for y in sorted(years.unique())}
    rows = pd.DataFrame(scores, columns=ARMS)
    grouped = rows.groupby([ids.storm_id, ids.valid_time]).mean().dropna().reset_index()
    once = paired(grouped, grouped[list(ARMS)].to_numpy())
    once["valid_times"] = once.pop("forecasts")
    return dict(by_year=annual, equal_valid_times=once)


def summary():
    """Check common settings and prepare the public score record.

    Returns
    -------
    dict
        Training counts, a controlled comparison of losses, calibration results,
        the two replay schedules and separate timing sensitivities. The test
        scores describe a retrospective study of a previously analysed archive.
    """
    base = OUT / "replay"
    archive = base / "test"
    identity = digest(confine(FREEZE))
    calibration = _read(base / "development/scores.json")
    evaluation = _read(archive / "scores.json")
    delayed = _read(archive / "latency.json")
    winds = _read(archive / "motion-winds.json")
    controls = _read(archive / "controls.json")
    if any(
        record["freeze_sha256"] != identity
        for record in (calibration, evaluation, delayed, winds, controls)
    ):
        raise ValueError("Different settings across calibration and evaluation")
    clocks = evaluation["clocks"]
    test = {}
    for name in ("archived", "scheduled"):
        values = clocks[name]
        test[name] = {**values, **_sensitivity(archive / name, values)}
    keys = (
        "coverage",
        "full_grid",
        "surface",
        "core_150km",
        "rapid_intensification",
        "ri_probability",
    )
    development = {
        name: {key: calibration["clocks"][name][key] for key in keys} for name in test
    }
    return dict(
        freeze_sha256=identity,
        years=dict(fit=[2016, 2022], calibration=[2023], test=[2024, 2025]),
        protocol=dict(
            scope=(
                "Retrospective. Settings frozen after 2023 calibration. Earlier models were "
                "evaluated on the same archive."
            ),
            raw=(
                "Original AIFS run at 12, 18 or 24 hours. Grid of 32 by 32 cells at 0.25 "
                "degrees."
            ),
            held="Same adaptor and reissue time with initial observations retained.",
            fresh=(
                "Update operational fixes and GOES observations without changing the AIFS run."
            ),
            target="Later zero-hour AIFS fields on shared valid cells.",
            full_grid=(
                "For each variable, divide MSE by squared fitting-period raw RMS error. "
                "Average over 28 variables, then forecasts within each cyclone, then "
                "cyclones."
            ),
            reduction_pct=(
                "100 times (1 - new error / reference error). Paired percentile limits from "
                "10,000 cyclone resamples with seed 42."
            ),
            surface="10 m zonal wind, 10 m meridional wind and mean sea-level pressure.",
            core_150km="All variables within 150 km of the original AIFS forecast centre.",
            archived=(
                "Last eligible archived issue with at least 6 hours remaining. Legacy "
                "satellite inputs assume availability at acquisition end."
            ),
            scheduled=(
                "Reissue 6 hours before validity. New GOES products require both "
                "acquisition and creation by issue. Assume 30 minutes after nominal marine "
                "advisories and 5 minutes after aircraft transmissions."
            ),
            equal_valid_times=(
                "Average scores by cyclone and valid time before within-cyclone averaging."
            ),
            ri=(
                "IBTrACS wind increase of at least 30 kt over 24 hours from validity. "
                "Threshold metrics weight cyclones equally. Hit, miss and false alarm "
                "counts are unweighted."
            ),
            nominal=(
                "Sensitivity only. Assumes CARQ can arrive at its nominal time without "
                "independent publication evidence."
            ),
            latency=(
                "Post hoc stress test. Apply a further 15 minutes of delivery delay to new "
                "reports and drop late GOES groups without replacing scans."
            ),
        ),
        training=_read(FREEZE)["ensemble"]["training"],
        loss_comparison_2023=_read(OUT / "losses.json"),
        calibration=development,
        test=test,
        sensitivity=dict(nominal=clocks["nominal"]["full_grid"], latency=delayed),
        wind_verification=winds,
        controls=controls,
        common_grid=common_grid(evaluation),
        exports_sha256=evaluation["exports"],
    )


if __name__ == "__main__":
    write_record(OUT / "summary.json", summary())
