#!/usr/bin/env python3
"""Sensitivity analyses integrated from the main-branch line (decision of 2026-12-15).

1. Trailing 365-day climatology (``clim_roll365``): mean of the raw-series
   observations dated in (origin - 365 d, origin], defined only when the
   window holds at least 180 observations (the rule of
   ``scripts/16_climatology_baseline.py``). Unlike that script, the window is
   filled from the raw station series (history from 2017, as for C1), so every
   v2 origin (2020-2024) is evaluated. Skill and DM-HLN use the implementation
   of ``scripts/17_climatology_baseline.py`` on the v2 sample of
   ``scripts/23_build_v2_aggregates.py`` (corrected STL+Ridge, SARIMA on the
   dates shared with persistence); BH is applied per station over all
   model-horizon tests, persistence included (42 tests), exactly as for C1 in
   script 17, so the C1 counts recomputed here reproduce the manuscript.

2. Calibration slope ``beta = rho / sqrt(alpha)``: slope of the least-squares
   regression of observations on forecasts. beta = 1 for a conditionally
   unbiased forecast; beta < 1 means the forecast anomalies are too large for
   its correlation (over-dispersed relative to the MSE optimum), beta > 1 too
   small. Computed from the v2 master table (no new inputs).

Outputs (evidence/paper_a/aggregates/v2/):
    sens_trailing365_skill_dm.csv, sens_trailing365_summary.json,
    calibration_slope_by_cell.csv, calibration_slope_summary.json

Usage:
    python scripts/28_trailing_climatology_calibration_slope.py \
        --predictions predictions_all_stations.csv \
        --override outputs/v2_predictions/stl_ridge_direct_v2.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.paper_a_series import load_daily  # noqa: E402

OUT = ROOT / "evidence/paper_a/aggregates/v2"
MIN_OBS = 180
WINDOW = pd.Timedelta(days=365)
CELL = ["dataset", "model", "horizon"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def trailing_mean(daily: pd.DataFrame, origins: pd.Series) -> np.ndarray:
    s = daily.dropna(subset=["pm10"]).sort_values("date")
    dates = s["date"].to_numpy()
    csum = np.concatenate([[0.0], np.cumsum(s["pm10"].to_numpy(float))])
    o = pd.to_datetime(origins).to_numpy()
    hi = np.searchsorted(dates, o, side="right")
    lo = np.searchsorted(dates, o - WINDOW.to_timedelta64(), side="right")
    n = hi - lo
    return np.where(n >= MIN_OBS, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)


def h4_summary(t: pd.DataFrame) -> dict:
    h4 = t[t.horizon >= 4]
    g = h4.groupby("model").agg(
        cells=("skill_clim", "size"),
        median_skill=("skill_clim", "median"),
        cells_positive=("skill_clim", lambda s: int((s > 0).sum())),
        n_better=("dm_direction", lambda s: int((s == "model_better").sum())),
        n_worse=("dm_direction", lambda s: int((s == "model_worse").sum())),
    )
    return {m: {k: (round(float(v), 4) if isinstance(v, float) else int(v)) for k, v in r.items()} for m, r in g.iterrows()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--override", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    m17 = _load("cl17", "scripts/17_climatology_baseline.py")
    m23 = _load("ag23", "scripts/23_build_v2_aggregates.py")
    dm = m17._load_dm_module()

    df, source = m23.build_sample(args.predictions, args.override)
    parts = []
    for ds, g in df.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        g["clim_roll365"] = trailing_mean(load_daily(ds), g["origin_date"])
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    n_undef = int(df.clim_roll365.isna().sum())

    # Expanding C1 on the same rows, recomputed here so both references share one BH family layout.
    df = m17.attach_climatology(df)
    tab = pd.concat([m17.score(df, "clim_roll365", dm), m17.score(df, "clim_mean", dm)], ignore_index=True)
    tab["source"] = source
    tab.to_csv(out / "sens_trailing365_skill_dm.csv", index=False)

    roll = tab[tab.baseline == "clim_roll365"]
    exp = tab[tab.baseline == "clim_mean"]
    med_h = roll.pivot_table(index="model", columns="horizon", values="skill_clim", aggfunc="median").round(4)
    both = roll.merge(exp, on=CELL, suffixes=("_roll", "_exp"))
    summary = {
        "source": source,
        "definition": "mean of raw-series observations in (origin-365d, origin], >=180 obs; BH per station over 42 tests (as C1)",
        "rows_with_undefined_reference": n_undef,
        "h_ge_4_trailing365": h4_summary(roll),
        "h_ge_4_expanding_C1_same_rows": h4_summary(exp),
        "median_skill_trailing365_by_horizon": {m: r.dropna().to_dict() for m, r in med_h.iterrows()},
        "skill_roll_minus_exp_abs_diff": {
            "median": round(float((both.skill_clim_roll - both.skill_clim_exp).abs().median()), 4),
            "max": round(float((both.skill_clim_roll - both.skill_clim_exp).abs().max()), 4),
        },
    }
    (out / "sens_trailing365_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    master = pd.read_csv(out / "master_diagnostic_table_v2.csv")
    b = master[CELL + ["n", "rho", "alpha"]].copy()
    b["beta"] = b.rho / np.sqrt(b.alpha)
    b.to_csv(out / "calibration_slope_by_cell.csv", index=False)
    by_m = b.groupby("model").beta.median().round(3).to_dict()
    by_mh = b.pivot_table(index="model", columns="horizon", values="beta", aggfunc="median").round(3)
    beta_sum = {
        "definition": "beta = rho / sqrt(alpha), slope of the OLS regression of y on the forecast",
        "median_beta_by_model": by_m,
        "median_beta_by_model_horizon": {m: r.to_dict() for m, r in by_mh.iterrows()},
        "cells_beta_lt_1_by_model": b.assign(lt=b.beta < 1).groupby("model").lt.sum().astype(int).to_dict(),
        "cells_by_model": b.groupby("model").size().astype(int).to_dict(),
    }
    (out / "calibration_slope_summary.json").write_text(json.dumps(beta_sum, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary["h_ge_4_trailing365"], indent=1))
    print("C1 same rows:", json.dumps(summary["h_ge_4_expanding_C1_same_rows"]))
    print("undefined rows:", n_undef, "| |roll-exp|:", summary["skill_roll_minus_exp_abs_diff"])
    print(med_h.to_string())
    print("beta:", by_m)
    print(by_mh.to_string())


if __name__ == "__main__":
    main()
