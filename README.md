# AIFS-TCSAT

## Overview

AIFS-TCSAT updates 28 AIFS weather fields on a 32 × 32 grid around each tropical cyclone. It uses operational fixes, GOES infrared imagery and satellite winds to move and reshape forecast features. A separate model estimates the probability of rapid intensification.

Training used 8,591 forecasts from 186 cyclones (2016–2022). Calibration used 28 cyclones (2023). The [retrospective replay](reports/refresh-scores.json) matched 1,974 forecasts from 50 cyclones (2024–2025) to the zero-hour fields of later ERA5-initialised AIFS runs. Normalised mean squared error (MSE) weights each cyclone equally.

| Reissue schedule | MSE reduction vs raw AIFS | MSE reduction vs initial observations held |
| --- | ---: | ---: |
| Original issue times | 9.59% | 1.54% |
| Six hours before validity | 14.83% | 7.20% |

The six-hour schedule allowed later observations on longer forecasts. The 95% cyclone bootstrap interval for the 7.20% reduction was 5.34–9.01%. On forecasts followed by rapid intensification, field error fell 8.01% relative to holding initial observations. Event probabilities showed no clear improvement. Grid minima estimated IBTrACS central pressure less accurately than raw AIFS.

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

The field experiments need a GPU and local AIFS, observation and verification archives. Follow `uv run python -m aifs_tcint.fields --help`, then `uv run python -m aifs_tcint.fields.spatial --help`. Add `--with h5py==3.16.0 --with urllib3==2.8.1` after `uv run` for the `images` stage. Run these stages in order.

```sh
uv run --with h5py==3.16.0 --with urllib3==2.8.1 python -m aifs_tcint.fields.refresh prepare
uv run python -m aifs_tcint.fields.refresh fit
uv run python -m aifs_tcint.fields.refresh freeze
uv run python -m aifs_tcint.fields.refresh replay development
uv run python -m aifs_tcint.fields.refresh replay test --export
uv run python -m aifs_tcint.fields.refresh losses
uv run python -m aifs_tcint.fields.refresh.latency
uv run python -m aifs_tcint.fields.refresh.motion_check
uv run python -m aifs_tcint.fields.refresh.controls
uv run python -m aifs_tcint.fields.refresh.summary
```

Maps and probabilities go to `outputs/field-v3/replay/test/`. The [score report](reports/refresh-scores.json) includes a three-seed loss comparison, delivery delays, two position corrections, comparisons with newer AIFS runs on shared cells, and checks against later GOES winds and IBTrACS.

## Citation

Pritthijit Nath (2026). [AIFS-TCSAT: Causal Forecast Corrections from Intermittent Satellite Observations](https://arxiv.org/abs/2611.36626).

The [citation file](CITATION.cff) provides machine-readable metadata for the software and paper.
