# AIFS-TCSAT

## Overview

AIFS-TCSAT updates tropical cyclone forecasts as new observations arrive. Each revision uses only operational fixes and satellite observations available by its issue time. Earlier forecasts stay unchanged, so the systems can be compared at the same lead and verification time.

The field adaptor revises 28 variables on a 32 × 32 grid around each cyclone. It also estimates intensity and the probability of rapid intensification. The multiyear experiment used 2016–2022 for training, 2023 for calibration and 2024–2025 for testing.

## Setup

Use Python 3.11 or 3.12 and `uv`. The lockfile pins the CUDA build of PyTorch.

```sh
uv sync --locked --extra dev
uv run aifs-tcint --help
uv run pytest -q
```

Tests that require the local forecast or observation archives skip when those files are absent.

## Reproduction

The [paper release](https://github.com/p3jitnath/aifs-tc-sat/tree/tccml-neurips-27) contains the 2023 experiment, including the storm assignments, audited scores and scripts for both figures. The scores and figures can be regenerated without the original forecast archive.

For the multiyear experiment, run `uv run python -m aifs_tcint.fields --help` for required inputs and stages. The pipeline uses local archives and writes corrected NetCDF maps and [scores](reports/field-scores.json) to `outputs/field-v1/`.

## Citation

Pritthijit Nath (2026). [AIFS-TCSAT: Causal Forecast Corrections from Intermittent Satellite Observations](https://arxiv.org/abs/2611.36626).

The [citation file](CITATION.cff) provides machine-readable metadata for the software and paper.
