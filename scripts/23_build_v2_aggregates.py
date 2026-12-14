#!/usr/bin/env python3
"""Phase 1.6: build the v2 aggregate tables on one consistent sample.

v2 sample (one per cell, used by every metric of that cell):
  - v1 row-level release, with ``stl_ridge_direct`` replaced by the corrected
    predictions (``--override``, task 1.4);
  - SARIMA restricted to the dates it shares with persistence (decision D3);
    all other models on their full v1 rows.

Per cell: skill and MAE skill vs persistence, alpha, stationary-bootstrap CI,
Skill_VP, flags, DM-HLN vs persistence (BH per station), Murphy components
(``residual_sq`` replaces the v1 label "irreducible"), skill and DM vs
climatology C1/C2 (BH per station and baseline), exceedance (abs_50,
p75_train, p90_train) and station metadata.

Outputs (evidence/paper_a/aggregates/v2/):
  predictions_v2_sample_index.csv.gz  (keys of the v2 sample; no values)
  master_diagnostic_table_v2.csv, dm_significance_v2.csv, murphy_v2.csv,
  exceedance_master_sample_v2.csv, alpha_threshold_sensitivity_v2.csv,
  model_family_summary_v2.csv, aggregates_v2_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.paper_a_series import load_daily  # noqa: E402
from src.diagnostics.bootstrap import alpha_ci_stationary, default_block_length  # noqa: E402

EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
OUT = ROOT / "evidence/paper_a/aggregates/v2"
KEYS = ["dataset", "horizon", "origin_date", "date"]
CELL = ["dataset", "model", "horizon"]
MODELS = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_sample(pred: Path, override: Path) -> tuple[pd.DataFrame, str]:
    if _sha(pred) != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    v1 = pd.read_csv(pred, parse_dates=["origin_date", "date"])
    ov = pd.read_csv(override, parse_dates=["origin_date", "date"])
    if set(ov.model) != {"stl_ridge_direct"}:
        raise SystemExit("override must contain only stl_ridge_direct")
    df = pd.concat([v1[v1.model != "stl_ridge_direct"], ov[v1.columns]], ignore_index=True)
    pers_keys = df[df.model == "persistence"][KEYS]
    sar = df[df.model == "sarima"].merge(pers_keys, on=KEYS, how="inner")
    df = pd.concat([df[df.model != "sarima"], sar], ignore_index=True)
    df = df.sort_values(["dataset", "model", "horizon", "origin_date"]).reset_index(drop=True)
    return df, f"v1+stl_ridge_direct_v2(sha256={_sha(override)[:12]})+sarima_common_dates"


def cell_metrics(df: pd.DataFrame) -> pd.DataFrame:
    pers = df[df.model == "persistence"][KEYS + ["y_pred"]].rename(columns={"y_pred": "y_pers"})
    rows = []
    for (ds, m, h), g in df[df.model != "persistence"].groupby(CELL, sort=True):
        g = g.merge(pers, on=KEYS, how="inner").sort_values("origin_date")
        y, f, p = g.y_true.to_numpy(float), g.y_pred.to_numpy(float), g.y_pers.to_numpy(float)
        n = len(y)
        L = default_block_length(n, int(h))
        lo, hi = alpha_ci_stationary(y, f, block_length=L, seed=42)
        so, sf = y.std(), f.std()
        rho = float(np.corrcoef(y, f)[0, 1])
        rows.append({
            "dataset": ds, "model": m, "horizon": int(h), "n": n,
            "skill": 1 - np.sqrt(np.mean((f - y) ** 2)) / np.sqrt(np.mean((p - y) ** 2)),
            "mae_skill": 1 - np.mean(np.abs(f - y)) / np.mean(np.abs(p - y)),
            "alpha": sf**2 / so**2, "alpha_ci_low": lo, "alpha_ci_high": hi, "ci_block_length": L,
            "rho": rho, "delta": (sf - rho * so) / so,
            "obs_mean_ug": y.mean(), "obs_std_ug": so, "std_pred_ug": sf,
        })
    t = pd.DataFrame(rows)
    t["skill_vp"] = t.skill * t.alpha
    t["collapse_flag"] = t.alpha < 0.5
    t["collapse_ci_flag"] = t.alpha_ci_high < 0.5
    t["inflation_flag"] = t.alpha > 1.5
    t["near_ideal_flag_0812"] = (t.skill > 0) & t.alpha.between(0.8, 1.2, inclusive="both")
    t["near_ideal_flag_ge08"] = (t.skill > 0) & (t.alpha >= 0.8)
    t["low_sample_flag"] = t.n < 30
    return t


def climatology(df: pd.DataFrame, m17) -> pd.DataFrame:
    dm = _load("dm05", "scripts/05_dm_significance.py")
    d = m17.attach_climatology(df)
    tab = pd.concat([m17.score(d, "clim_mean", dm), m17.score(d, "clim_month", dm)], ignore_index=True)
    wide = tab.pivot_table(index=CELL, columns="baseline",
                           values=["skill_clim", "dm_stat", "dm_pval_bh", "dm_significant"], aggfunc="first")
    wide.columns = [f"{a}_{b}".replace("skill_clim_", "skill_").replace("dm_", "dm_clim_") for a, b in wide.columns]
    wide = wide.reset_index()
    wide = wide.rename(columns={c: c.replace("dm_clim_stat", "dm_clim_stat") for c in wide.columns})
    return wide, tab


def exceedance(df: pd.DataFrame, m03, m22) -> pd.DataFrame:
    rows = []
    for ds, g in df.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        o = g.origin_date.to_numpy("datetime64[ns]")
        daily = load_daily(ds).dropna()
        thr = {"abs_50": np.full(len(g), 50.0)}
        for q in (75, 90):
            thr[f"p{q}_train"] = m22.expanding_percentile(daily.date.to_numpy("datetime64[ns]"), daily.pm10.to_numpy(float), o, q)
        for ttype, tv in thr.items():
            gg = g.assign(threshold_value=tv).dropna(subset=["threshold_value"])
            for (m, h), c in gg.groupby(["model", "horizon"], sort=True):
                met = m03._event_metrics(c.y_true.to_numpy(float), c.y_pred.to_numpy(float), c.threshold_value.to_numpy(float))
                rows.append({"dataset": ds, "model": m, "horizon": int(h), "threshold_type": ttype,
                             "threshold_value": float(c.threshold_value.mean()), **met})
    t = pd.DataFrame(rows)
    t["false_alarm_ratio"] = 1 - t.precision
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--override", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    m05 = _load("dm05", "scripts/05_dm_significance.py")
    m07 = _load("mu07", "scripts/07_murphy_decomposition.py")
    m03 = _load("ex03", "scripts/03_exceedance_analysis.py")
    m17 = _load("cl17", "scripts/17_climatology_baseline.py")
    m22 = _load("ex22", "scripts/22_exceedance_v2.py")

    df, source = build_sample(args.predictions, args.override)
    df[KEYS + ["model"]].assign(origin_date=lambda x: x.origin_date.dt.strftime("%Y-%m-%d"),
                                date=lambda x: x.date.dt.strftime("%Y-%m-%d")).to_csv(
        out / "predictions_v2_sample_index.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    cells = cell_metrics(df)
    dmt = m05.build_dm_table(df.assign(origin_date=df.origin_date.dt.strftime("%Y-%m-%d"), date=df.date.dt.strftime("%Y-%m-%d")))
    dmt.to_csv(out / "dm_significance_v2.csv", index=False)
    mur = m07.build_murphy_table(df)
    mur.to_csv(out / "murphy_v2.csv", index=False)
    clim_w, _ = climatology(df, m17)
    exc = exceedance(df, m03, m22)
    exc.to_csv(out / "exceedance_master_sample_v2.csv", index=False)
    exc_w = exc.pivot_table(index=CELL, columns="threshold_type", values=["recall", "precision", "false_alarm_ratio", "base_rate", "flag_rate"])
    exc_w.columns = [f"{a}_{b}" for a, b in exc_w.columns]
    exc_w = exc_w.reset_index()

    meta = pd.read_csv(ROOT / "evidence/paper_a/aggregates/master_diagnostic_table.csv")[
        ["dataset", "station_id", "station_name", "province", "station_type", "station_class", "lat", "lon", "altitude_m", "dem_code"]
    ].drop_duplicates("dataset")
    master = (cells
              .merge(dmt[CELL + ["n_pairs", "dm_stat", "dm_pval_raw", "dm_pval_bh", "dm_significant"]], on=CELL, how="left")
              .merge(mur[CELL + ["mse", "bias_sq", "cond_bias_sq", "residual_sq"]], on=CELL, how="left")
              .merge(clim_w, on=CELL, how="left")
              .merge(exc_w, on=CELL, how="left")
              .merge(meta, on="dataset", how="left"))
    master["dm_direction"] = np.select([master.dm_significant & (master.dm_stat > 0), master.dm_significant & (master.dm_stat < 0)],
                                       ["better_than_persistence", "worse_than_persistence"], "not_significant")
    master["source"] = source
    if len(master) != 595 or (master.n != master.n_pairs).any():
        raise SystemExit("Master table integrity check failed (595 cells; n == n_pairs)")
    master.to_csv(out / "master_diagnostic_table_v2.csv", index=False)

    sens = []
    groups = {m: [m] for m in MODELS} | {"ML combined": ["hgb_direct", "ridge_direct"], "all models": MODELS}
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        for gname, ms in groups.items():
            x = master[master.model.isin(ms)]
            k = int((x.alpha < thr).sum())
            sens.append({"threshold": thr, "group": gname, "collapsed_cells": k, "total_cells": len(x), "collapse_rate_pct": round(100 * k / len(x), 1)})
    pd.DataFrame(sens).to_csv(out / "alpha_threshold_sensitivity_v2.csv", index=False)

    g = master.groupby("model")
    fam = pd.DataFrame({
        "n_cells": g.size(), "median_n": g.n.median(),
        "median_skill": g.skill.median(), "positive_skill_cells": g.skill.apply(lambda s: int((s > 0).sum())),
        "dm_better": g.dm_direction.apply(lambda s: int((s == "better_than_persistence").sum())),
        "dm_worse": g.dm_direction.apply(lambda s: int((s == "worse_than_persistence").sum())),
        "median_alpha": g.alpha.median(), "collapsed_cells": g.collapse_flag.sum(), "collapsed_ci_cells": g.collapse_ci_flag.sum(),
        "inflated_cells": g.inflation_flag.sum(),
        "near_ideal_0812": g.near_ideal_flag_0812.sum(), "near_ideal_ge08": g.near_ideal_flag_ge08.sum(),
        "median_skill_vp": g.skill_vp.median(), "median_rho": g.rho.median(), "median_delta": g.delta.median(),
        "median_skill_clim_mean": g.skill_clim_mean.median(), "median_skill_clim_month": g.skill_clim_month.median(),
        "median_share_bias": (master.bias_sq / master.mse).groupby(master.model).median(),
        "median_share_cond_bias": (master.cond_bias_sq / master.mse).groupby(master.model).median(),
        "median_share_residual": (master.residual_sq / master.mse).groupby(master.model).median(),
        "mean_recall_p75_train": g.recall_p75_train.mean(), "mean_recall_p90_train": g.recall_p90_train.mean(),
        "mean_recall_abs_50": g.recall_abs_50.mean(), "mean_precision_p75_train": g.precision_p75_train.mean(),
        "median_far_p75_train": g.false_alarm_ratio_p75_train.median(),
    }).round(4).reset_index()
    fam.to_csv(out / "model_family_summary_v2.csv", index=False)

    h4 = master[master.horizon >= 4].groupby("model")
    summary = {
        "source": source,
        "cells": int(len(master)),
        "model_family_summary": fam.set_index("model").to_dict(orient="index"),
        "h_ge_4": {
            "median_skill_vs_persistence": h4.skill.median().round(4).to_dict(),
            "median_skill_clim_mean": h4.skill_clim_mean.median().round(4).to_dict(),
            "median_skill_clim_month": h4.skill_clim_month.median().round(4).to_dict(),
        },
        "persistence_skill_vs_clim_mean_by_h": None,
    }
    (out / "aggregates_v2_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(fam.set_index("model").T.to_string())


if __name__ == "__main__":
    main()
