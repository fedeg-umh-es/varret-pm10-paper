#!/usr/bin/env python3
"""Phase 1.5b: exceedance metrics, v2.

Threshold variants per row (dataset, origin):
  abs_50     : fixed 50 ug/m3 (EU daily limit value for PM10).
  p75_v1/p90_v1 : v1 rule (scripts/03_exceedance_analysis.py): percentile of the
               y_true values present in the predictions table up to the origin.
               Recomputed to check reproduction of the v1 table.
  p75_train/p90_train : percentile of the observed raw series dated <= origin
               (history from 2017; same window as model training) - fixes N2.

Event metrics use ``_event_metrics`` from scripts/03_exceedance_analysis.py.
Persistence is included as a reference. ``--override`` replaces model rows
(corrected STL+Ridge). SARIMA is scored on its own rows (sparse origins).

Outputs: evidence/paper_a/aggregates/v2/exceedance_v2.csv, exceedance_v2_summary.json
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

EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
OUT = ROOT / "evidence/paper_a/aggregates/v2"


def _mod03():
    spec = importlib.util.spec_from_file_location("ex03", ROOT / "scripts/03_exceedance_analysis.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expanding_percentile(values_dates: np.ndarray, values: np.ndarray, origins: np.ndarray, q: float) -> np.ndarray:
    """Percentile of values with date <= origin, computed once per unique origin."""
    order = np.argsort(values_dates)
    vd, vv = values_dates[order], values[order]
    uniq = np.unique(origins)
    k = np.searchsorted(vd, uniq, side="right")
    res = {o: (np.percentile(vv[:kk], q) if kk > 0 else np.nan) for o, kk in zip(uniq, k)}
    return np.array([res[o] for o in origins])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--override", type=Path)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    if _sha(args.predictions) != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    ex03 = _mod03()
    v1 = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    df, tag = v1, "v1"
    if args.override:
        ov = pd.read_csv(args.override, parse_dates=["origin_date", "date"])
        df = pd.concat([v1[~v1.model.isin(set(ov.model))], ov[v1.columns]], ignore_index=True)
        tag = f"v1+override({','.join(sorted(set(ov.model)))};sha256={_sha(args.override)[:12]})"

    rows = []
    for ds, g in df.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        o = g.origin_date.to_numpy("datetime64[ns]")
        # v1 history: y_true of the v1 predictions table for this dataset (all models' rows).
        h1 = v1[v1.dataset == ds][["date", "y_true"]].dropna().drop_duplicates("date")
        daily = load_daily(ds).dropna()
        thr = {"abs_50": np.full(len(g), 50.0)}
        for q in (75, 90):
            thr[f"p{q}_v1"] = expanding_percentile(h1.date.to_numpy("datetime64[ns]"), h1.y_true.to_numpy(float), o, q)
            thr[f"p{q}_train"] = expanding_percentile(daily.date.to_numpy("datetime64[ns]"), daily.pm10.to_numpy(float), o, q)
        for ttype, tv in thr.items():
            gg = g.assign(threshold_value=tv).dropna(subset=["threshold_value"])
            for (m, h), c in gg.groupby(["model", "horizon"], sort=True):
                met = ex03._event_metrics(c.y_true.to_numpy(float), c.y_pred.to_numpy(float), c.threshold_value.to_numpy(float))
                rows.append({"dataset": ds, "model": m, "horizon": int(h), "threshold_type": ttype,
                             "threshold_value": float(c.threshold_value.mean()), "n": len(c), **met})
    t = pd.DataFrame(rows)
    t["false_alarm_ratio"] = 1 - t["precision"]
    t["source"] = tag
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out_dir / "exceedance_v2.csv", index=False)

    # Reproduction check of v1 p75/p90/abs_50 for models unchanged by the override.
    ex_v1 = pd.read_csv(ROOT / "evidence/paper_a/aggregates/exceedance_all_stations.csv")
    chk = t[t.threshold_type.isin(["p75_v1", "p90_v1", "abs_50"])].copy()
    chk["threshold_type"] = chk.threshold_type.str.replace("_v1", "", regex=False)
    j = chk.merge(ex_v1, on=["dataset", "model", "horizon", "threshold_type"], suffixes=("", "_ref"))
    unchanged = ~j.model.isin(set(pd.read_csv(args.override).model) if args.override else set())
    diff = (j.recall - j.recall_ref).abs()[unchanged]

    agg = t.groupby(["threshold_type", "model"]).agg(
        mean_recall=("recall", "mean"), mean_precision=("precision", "mean"),
        median_far=("false_alarm_ratio", "median"), mean_base_rate=("base_rate", "mean"),
        mean_flag_rate=("flag_rate", "mean"), median_threshold=("threshold_value", "median"),
    ).round(4)
    h3 = t[t.horizon >= 3].groupby(["threshold_type", "model"]).recall.mean().round(4)
    summary = {
        "source": tag,
        "v1_reproduction_max_abs_diff_recall": float(np.nanmax(diff)) if len(diff) else None,
        "v1_reproduction_rows_compared": int(unchanged.sum()),
        "by_threshold_model": {f"{a}|{b}": r.to_dict() for (a, b), r in agg.iterrows()},
        "mean_recall_h_ge_3": {f"{a}|{b}": v for (a, b), v in h3.items()},
    }
    (args.out_dir / "exceedance_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(agg.to_string())
    print("v1 reproduction max |diff recall|:", summary["v1_reproduction_max_abs_diff_recall"])


if __name__ == "__main__":
    main()
