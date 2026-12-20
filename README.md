# AIFS-TCSAT

## Overview

AIFS-TCSAT updates tropical cyclone forecasts as new observations arrive. Each revision uses only operational fixes and satellite observations available by its issue time. Earlier forecasts stay unchanged, so the systems can be compared at the same lead and verification time.

This release covers 30 cyclones from 2023 and 30,909 matched forecasts at leads of 6–24 hours. Mean absolute wind error averaged across cyclones was 10.044 kt for AIFS-TC, 9.927 kt with operational fixes and 9.410 kt with fixes and satellite observations.

## Setup

Use Python 3.11 or 3.12 and `uv`. The lockfile pins the CUDA build of PyTorch.

```sh
uv sync --locked --extra dev
uv run aifs-tcint --help
uv run pytest -q
```

Tests that require the local forecast or observation archives skip when those files are absent.

## Reproduction

```sh
uv run python workshop/reproduce.py
uv run python workshop/generate_figures.py
```

The first command resamples the released storm scores within folds and basins, then checks the estimates and 95% intervals against the paper. The second writes both figures to `outputs/workshop/`.

With the original archive, add `--outputs outputs` to the first command to verify the prediction files and rebuild the storm scores. Training and replay use the settings in `configs/default.yaml` and the commands listed by `aifs-tcint --help`.

## Citation

Pritthijit Nath (2026). [AIFS-TCSAT: Causal Forecast Corrections from Intermittent Satellite Observations](https://arxiv.org/abs/2611.36626).

The [citation file](CITATION.cff) provides machine-readable metadata for the software and paper.
