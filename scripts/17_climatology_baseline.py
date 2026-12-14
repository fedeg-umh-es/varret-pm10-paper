#!/usr/bin/env python3
"""Phase 1.1: RMSE skill and DM-HLN tests of every cell against climatology.

Baselines (src/evaluation/climatology.py), computed from the raw station
series with history from 2017 and only data dated <= origin:
  C1 ``clim_mean``  : expanding mean of the training window.
  C2 ``clim_month`` : expanding mean of the target's calendar month (sensitivity).

Each model is compared with the climatology evaluated on exactly its own rows
(so SARIMA uses its own sparse origins). DM-HLN uses the implementation of
``scripts/05_dm_significance.py``; BH adjustment is applied per station and
per baseline, as a family separate from the persistence tests.

A row-level-only variant of C1 (history from 2020-01-02, evaluation from 2021)
is also computed to quantify the effect of the missing pre-2020 history.

Note: ``stl_ridge_direct`` rows are the v1 predictions, which carry the
level double-counting defect (see docs/review/2026-12-14_phase0_verification.md);
they are reported for completeness and will be superseded after task 1.4.

Usage:
    python scripts/17_climatology_baseline.py --predictions predictions_all_stations.csv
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

from src.data.paper_a_series import DATASETS, load_daily  # noqa: E402
from src.evaluation.climatology import climatology_at_origins  # noqa: E402

OUT_DIR = ROOT / "evidence/paper_a/aggregates/v2"
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"


def _load_dm_module():
    spec = importlib.util.spec_from_file_location("dm05", ROOT / "scripts/05_dm_significance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def attach_climatology(pred: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for ds, g in pred.groupby("dataset", sort=True):
        daily = load_daily(ds)
        c = climatology_at_origins(daily, g["origin_date"], g["date"])
        g = g.reset_index(drop=True).join(c)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def attach_rowlevel_climatology(pred: pd.DataFrame) -> pd.DataFrame:
    obs = pred[pred.model == "persistence"][["dataset", "date", "y_true"]].drop_duplicates(["dataset", "date"])
    parts = []
    for ds, g in pred.groupby("dataset", sort=True):
        series = obs[obs.dataset == ds].rename(columns={"y_true": "pm10"})[["date", "pm10"]]
        c = climatology_at_origins(series, g["origin_date"], g["date"])
        parts.append(g.reset_index(drop=True).assign(clim_mean_rowlevel=c["clim_mean"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def score(df: pd.DataFrame, clim_col: str, dm) -> pd.DataFrame:
    rows = []
    for (ds, m, h), g in df.groupby(["dataset", "model", "horizon"], sort=True):
        g = g.dropna(subset=[clim_col, "y_true", "y_pred"]).sort_values("origin_date")
        if g.empty:
            continue
        e_m = (g.y_true - g.y_pred) ** 2
        e_c = (g.y_true - g[clim_col]) ** 2
        rmse_m, rmse_c = float(np.sqrt(e_m.mean())), float(np.sqrt(e_c.mean()))
        stat, p = dm._dm_hln((e_c - e_m).to_numpy(float), int(h))
        rows.append({
            "dataset": ds, "model": m, "horizon": int(h), "baseline": clim_col, "n": len(g),
            "rmse_model": rmse_m, "rmse_clim": rmse_c, "skill_clim": 1 - rmse_m / rmse_c,
            "dm_stat": stat, "dm_pval_raw": p,
        })
    t = pd.DataFrame(rows)
    t["dm_pval_bh"] = np.nan
    for _, idx in t.groupby(["dataset", "baseline"]).groups.items():
        t.loc[idx, "dm_pval_bh"] = dm._bh_adjust(t.loc[idx, "dm_pval_raw"])
    t["dm_significant"] = t["dm_pval_bh"] < 0.05
    t["dm_direction"] = np.select(
        [t.dm_significant & (t.dm_stat > 0), t.dm_significant & (t.dm_stat < 0)],
        ["model_better", "model_worse"], default="not_significant",
    )
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--override", type=Path, help="predictions CSV whose models replace v1 rows (task 1.4)")
    args = ap.parse_args()
    if _sha256(args.predictions) != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dm = _load_dm_module()

    pred = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    source = "v1"
    if args.override:
        ov = pd.read_csv(args.override, parse_dates=["origin_date", "date"])
        pred = pd.concat([pred[~pred.model.isin(set(ov.model))], ov[pred.columns]], ignore_index=True)
        source = f"v1+override({','.join(sorted(set(ov.model)))};sha256={_sha256(args.override)[:12]})"
    if sorted(pred.dataset.unique()) != DATASETS:
        raise SystemExit("Dataset set differs from src/data/paper_a_series.DATASETS")
    df = attach_climatology(pred)
    if df.clim_mean.isna().any():
        raise SystemExit("C1 undefined for some rows (no history before origin)")
    hist = df.groupby("dataset").n_hist.min()

    main_tab = pd.concat([score(df, "clim_mean", dm), score(df, "clim_month", dm)], ignore_index=True)
    main_tab["source"] = source
    main_tab.to_csv(args.out_dir / "climatology_skill_dm.csv", index=False)

    # Row-level-only variant vs raw-series C1, both evaluated on origins >= 2021.
    rl = attach_rowlevel_climatology(df)
    rl = rl[rl.origin_date >= pd.Timestamp("2021-01-01")]
    var = pd.concat([score(rl, "clim_mean", dm), score(rl, "clim_mean_rowlevel", dm)], ignore_index=True)
    var_w = var.pivot_table(index=["dataset", "model", "horizon"], columns="baseline", values="skill_clim").reset_index()
    var_w.to_csv(args.out_dir / "climatology_variant_comparison.csv", index=False)

    med = main_tab.pivot_table(index=["baseline", "model"], columns="horizon", values="skill_clim", aggfunc="median").round(4)
    sig = main_tab.groupby(["baseline", "model", "dm_direction"]).size().unstack(fill_value=0)
    h4 = main_tab[main_tab.horizon >= 4]
    h4_sum = h4.groupby(["baseline", "model"]).agg(
        median_skill=("skill_clim", "median"),
        share_positive=("skill_clim", lambda s: float((s > 0).mean())),
        n_better=("dm_direction", lambda s: int((s == "model_better").sum())),
        n_worse=("dm_direction", lambda s: int((s == "model_worse").sum())),
        cells=("skill_clim", "size"),
    ).round(4)
    checkpoint = {
        b: {m: float(h4_sum.loc[(b, m), "median_skill"]) for m in ["hgb_direct", "ridge_direct"]}
        for b in ["clim_mean", "clim_month"]
    }
    trig = {b: all(v <= 0 for v in d.values()) for b, d in checkpoint.items()}
    var_diff = (var_w["clim_mean"] - var_w["clim_mean_rowlevel"]).abs()
    summary = {
        "source": source,
        "min_history_days_at_first_origin_by_dataset": hist.astype(int).to_dict(),
        "median_skill_clim_by_horizon": {f"{b}|{m}": r.dropna().to_dict() for (b, m), r in med.iterrows()},
        "h_ge_4_summary": {f"{b}|{m}": r.to_dict() for (b, m), r in h4_sum.iterrows()},
        "dm_direction_counts": {f"{b}|{m}": r.to_dict() for (b, m), r in sig.iterrows()},
        "checkpoint_median_skill_h_ge_4": checkpoint,
        "checkpoint_triggered_both_hgb_and_ridge_le_0": trig,
        "variant_rowlevel_vs_raw_abs_diff_skill": {"median": float(var_diff.median()), "max": float(var_diff.max())},
    }
    (args.out_dir / "climatology_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(med.to_string())
    print("\nh>=4 summary:\n", h4_sum.to_string())
    print("\nDM direction counts:\n", sig.to_string())
    print("\nCheckpoint:", json.dumps(checkpoint), "triggered:", trig)
    print("Row-level variant |diff| median/max:", summary["variant_rowlevel_vs_raw_abs_diff_skill"])


if __name__ == "__main__":
    main()
