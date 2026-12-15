# P33 — Variance Retention and Diagnostic Skill Adjustment in Multi-Horizon PM10 Forecasting Under Rolling-Origin Evaluation
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20185328.svg)](https://doi.org/10.5281/zenodo.20185328)

## Paper A daily multi-station revision

The canonical manuscript line targets Environmental Modelling & Software and lives in the [EMS submission package](submission_package/ems/README.md) (decision of 2026-12-15, `docs/review/2026-12-14_decisions_D1-D3.md`). It evaluates five comparators, including the corrected STL+Ridge, with derived evidence in `evidence/paper_a/aggregates/v2/`. The earlier four-comparator post-evaluation (`evidence/paper_a/four_model_revision/`, `outputs/p4_phase1/`) and its [implementation audit](audit/paper_a_four_models/README.md) are kept as historical evidence and as the source of the sensitivity analyses integrated from that line.

This repository is a paper-first research codebase for P33. It is designed to support a reproducible analysis of whether positive multi-horizon forecasting skill for daily PM10 under rolling-origin evaluation reflects credible operational value or instead coincides with variance collapse and plausible ghost skill.

## Current Work Package

The active scope is restricted to the post-evaluation of E1-RR outputs through variance retention, `alpha`, and `skill_vp` diagnostics.

Do not mix this work package with E2-MET, E3-PROB, meteorological ablations, probabilistic extensions, or new model-family exploration.

See `docs/e1_rr_post_evaluation_contract.md` before running or modifying the pipeline.

## Scientific Question

P33 evaluates whether a model can outperform a persistence baseline across horizons up to 7 days while still preserving enough dynamic variability to remain operationally interpretable. The central diagnostic is the joint reading of:

- `skill`: baseline-relative forecast improvement
- `alpha`: variance-retention indicator
- `skill_vp`: auxiliary diagnostic adjustment combining skill and variance retention

High skill with `alpha` near 1 supports stronger dynamic credibility. High skill with very low `alpha` is treated as a plausible ghost-skill pattern.

## Scope

In scope:

- daily PM10 forecasting
- leakage-free rolling-origin evaluation
- train-only preprocessing when needed inside each split
- persistence as mandatory baseline
- optional seasonal persistence if temporal structure justifies it
- linear or autoregressive models
- one boosting tabular model with lagged inputs
- variance-retention diagnostics and final tabular outputs for the paper

Out of scope:

- notebooks
- figures as a development target
- additional model families
- unrelated exploratory analyses
- generic public API design

## Repository Layout

The repository contains legacy materials from earlier work and a new minimal P33-oriented structure. The P33 pipeline lives in the following directories:

- `configs/`: dataset, experiment, and evaluation configuration
- `scripts/`: executable entry points for the paper workflow
- `src/`: core implementation modules
- `tests/`: conceptual tests for rolling-origin, skill, and variance diagnostics
- `docs/`: protocol, data dictionary, and runbook

## Data Contracts

Canonical processed dataset:

- `date`
- `y`

Predictions table:

- `dataset`
- `model`
- `fold`
- `origin_date`
- `horizon`
- `date`
- `y_true`
- `y_pred`

Aggregated skill table:

- `dataset`
- `model`
- `horizon`
- `skill`

Final diagnostic table:

- `dataset`
- `model`
- `horizon`
- `skill`
- `alpha`
- `skill_vp`
- `collapse_flag`
- `inflation_flag`
- `near_ideal_flag`

Required project output:

- `outputs/tables/variance_retention_summary.csv`

## Pipeline

1. Validate raw daily PM10 data.
2. Build canonical processed datasets with columns `date` and `y`.
3. Generate leakage-free rolling-origin splits with `Hmax = 7`.
4. Run persistence and optional seasonal persistence baselines.
5. Run linear/autoregressive models.
6. Run one lag-based boosting model.
7. Build skill tables relative to persistence.
8. Build the variance-retention summary table.
9. Write a run summary referencing the final P33 output table.

## Execution

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the minimal paper pipeline:

```bash
python scripts/run_p33_pipeline.py
```

## Paper A empirical reproduction

The submitted case study uses the 2023 hourly Madrid Open Data archive for
Casa de Campo (station 024, PM10 magnitude 10). The checked-in archive is
verified by SHA-256; invalid measurements remain missing and are never filled
from the future.

```bash
make data          # re-download, verify, and parse the official archive
make reproduce     # rolling-origin + 80/20 holdout + figures
make paper         # compile the manuscript
make test          # causal-protocol and metric tests
```

For the exact empirical software environment used in the committed rerun:

```bash
pip install -r requirements-reproduction.txt
```

The SARIMA evaluation updates state at every hourly origin and can take about
15 minutes on a laptop. Row-level prediction artifacts and their aggregate
tables are in `outputs/reproduction/`. The recovery and discrepancy audit is
in `docs/empirical_reproducibility_audit.md`.

Run the variance-retention table only:

```bash
python scripts/07_build_variance_retention_table.py
```

Run tests:

```bash
pytest
```

Build the two submission figures and compile `paper_a.tex` with BibTeX:

```bash
make paper
```

The horizon-wise figure inputs are stored in
`data/manuscript/paper_a_horizon_metrics.csv`. Event metrics are stored as the
across-horizon ranges reported by the manuscript because the underlying hourly
event-level predictions are not distributed in this repository.

## Notes

This repository is oriented to the P33 paper workflow rather than a general-purpose forecasting package. The implementation is intentionally restrained, explicit, and auditable.
## Citation

If you use this software, please cite:

> García Crespi, F. (2026). varret-pm10-paper: Variance Retention and Diagnostic Skill Adjustment in Multi-Horizon PM10 Forecasting (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.20185328
