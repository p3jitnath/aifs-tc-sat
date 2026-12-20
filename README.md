# AIFS-TCSAT

## Overview

AIFS-TCSAT updates tropical cyclone forecasts as new observations arrive. Each revision uses only operational fixes and satellite observations available by its issue time. Earlier forecasts stay unchanged, so the systems can be compared at the same lead and verification time.

The multiyear experiments fit models on 2016–2022 cyclones, calibrate them on 2023 and evaluate them on 2024–2025. The inputs include AIFS forecasts, operational storm reports and geostationary, microwave and radar imagery.

## Setup

Use Python 3.11 or 3.12 and `uv`. The lockfile pins the CUDA build of PyTorch.

```sh
uv sync --locked --extra dev
uv run aifs-tcint --help
uv run pytest -q
```

Tests that require the local forecast or observation archives skip when those files are absent.

## Reproduction

The [paper release](https://github.com/p3jitnath/aifs-tc-sat/tree/tccml-neurips-27) contains the 2023 experiment, including the storm assignments, audited scores and scripts for both figures. It runs without downloading the original forecast archive. The multiyear pipeline on `main` requires the local datasets and model checkpoints.

## Citation

Pritthijit Nath (2026). [AIFS-TCSAT: Causal Forecast Corrections from Intermittent Satellite Observations](https://arxiv.org/abs/2611.36626).

The [citation file](CITATION.cff) provides machine-readable metadata for the software and paper.
