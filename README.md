# AIFS-TCSAT

## Overview

AIFS-TCSAT revises tropical cyclone forecasts as operational fixes and satellite observations arrive. It updates 28 fields on a 32 × 32 grid and estimates the probability of rapid intensification. Reissues cover 6–24 hours ahead. The replay treats satellite scans as available when acquisition ends.

The spatial model trained on 192 cyclones (2016–2022) and used 2023 for calibration. On 51 cyclones with matching analyses (2024–2025), full-grid mean squared error fell 8.43% against raw AIFS after normalising each field. The AIFS-only control achieved 8.47%. The revised maps smoothed peak winds during rapid intensification.

## Setup

Use Python 3.11 or 3.12 and `uv`. The lockfile pins the CUDA build of PyTorch.

```sh
uv sync --locked --extra dev
uv run aifs-tcint --help
uv run pytest -q
```

Tests that require the local forecast or observation archives skip when those files are absent.

## Reproduction

The [paper release](https://github.com/p3jitnath/aifs-tc-sat/tree/tccml-neurips-27) reproduces the 2023 results and both figures for 30 cyclones from the released scores. The original prediction archive supports a separate check of all 30,909 matched forecasts.

For the multiyear study, follow the stages listed by `uv run python -m aifs_tcint.fields --help`, then `uv run python -m aifs_tcint.fields.spatial --help`. Both require local archives. To build the historical NOAA training images, run

```sh
uv run --with h5py==3.16.0 --with urllib3==2.8.1 python -m aifs_tcint.fields.spatial images
```

The replay writes maps to `outputs/field-v2/replay/paired/test/fields.nc`. The [paired scores](reports/spatial-scores.json) include lead times, storm counts and uncertainty. The [earlier scores](reports/field-scores.json) cover the first field model.

After verification, run the [fixed-time replay](reports/observation-updates.json) and [exploratory peak-wind comparison](reports/peak-wind-scores.json). With issue time fixed on 1,974 matched forecasts, new observations cut error by 0.43% compared with retaining the initial observations.

```sh
uv run python -m aifs_tcint.fields.spatial.freshness development
uv run python -m aifs_tcint.fields.spatial.freshness test
uv run python -m aifs_tcint.fields.spatial.peak_wind --exploratory
```

Match `outputs/field-v2/peak-wind/test/wind_updates.npz` to the original maps by `snapshot_id` and `sample_id`. Add `du` and `dv` to `10u` and `10v` in m/s. The 2024–2025 results motivated this adjustment, so it needs independent validation.

## Citation

Pritthijit Nath (2026). [AIFS-TCSAT: Causal Forecast Corrections from Intermittent Satellite Observations](https://arxiv.org/abs/2611.36626).

The [citation file](CITATION.cff) provides machine-readable metadata for the software and paper.
