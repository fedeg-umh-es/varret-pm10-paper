#!/usr/bin/env python3
"""Phase 1.5a: stationary block-bootstrap CIs for alpha, per cell.

For each (dataset, model, horizon) the pairs are ordered by origin_date and
resampled with the stationary bootstrap (src/diagnostics/bootstrap.py),
B=1000, seed 42, percentile 95 % CI. Mean block length
L = max(h, round(n^(1/3))) (primary) and L = 30 (sensitivity).
The v1 i.i.d. CI (src/diagnostics/variance.py) is recomputed and checked
against master_diagnostic_table.csv to confirm the comparison is like-for-like.

``--override`` replaces the rows of the models it contains (task 1.4).
Outputs: evidence/paper_a/aggregates/v2/alpha_ci_block_bootstrap.csv, *_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnostics.bootstrap import alpha_ci_stationary, default_block_length  # noqa: E402
from src.diagnostics.variance import _bootstrap_alpha_ci  # noqa: E402

EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
OUT = ROOT / "evidence/paper_a/aggregates/v2"
MODELS = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--override", type=Path)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    if _sha(args.predictions) != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    df = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    tag = "v1"
    if args.override:
        ov = pd.read_csv(args.override, parse_dates=["origin_date", "date"])
        df = pd.concat([df[~df.model.isin(set(ov.model))], ov[df.columns]], ignore_index=True)
        tag = f"v1+override({','.join(sorted(set(ov.model)))};sha256={_sha(args.override)[:12]})"
    df = df[df.model.isin(MODELS)]

    rows = []
    for (ds, m, h), g in df.groupby(["dataset", "model", "horizon"], sort=True):
        g = g.sort_values("origin_date")
        y, f = g.y_true.to_numpy(float), g.y_pred.to_numpy(float)
        n = len(y)
        L = default_block_length(n, int(h))
        lo_iid, hi_iid = _bootstrap_alpha_ci(g)  # v1 procedure, same seed and row order as v1 input
        lo_b, hi_b = alpha_ci_stationary(y, f, block_length=L, seed=42)
        lo_30, hi_30 = alpha_ci_stationary(y, f, block_length=30, seed=42)
        rows.append({
            "dataset": ds, "model": m, "horizon": int(h), "n": n, "alpha": float(f.var() / y.var()),
            "ci_iid_low": lo_iid, "ci_iid_high": hi_iid,
            "block_length": L, "ci_block_low": lo_b, "ci_block_high": hi_b,
            "ci_block30_low": lo_30, "ci_block30_high": hi_30,
        })
    t = pd.DataFrame(rows)
    t["source"] = tag
    for k in ("iid", "block", "block30"):
        lo, hi = t[f"ci_{k}_low"], t[f"ci_{k}_high"]
        t[f"{k}_crosses_0.5"] = (lo < 0.5) & (hi >= 0.5)
        t[f"{k}_entirely_below_0.5"] = hi < 0.5
    t["width_ratio_block_vs_iid"] = (t.ci_block_high - t.ci_block_low) / (t.ci_iid_high - t.ci_iid_low)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out_dir / "alpha_ci_block_bootstrap.csv", index=False)

    master = pd.read_csv(ROOT / "evidence/paper_a/aggregates/master_diagnostic_table.csv")
    j = t.merge(master[["dataset", "model", "horizon", "alpha_ci_low", "alpha_ci_high"]], on=["dataset", "model", "horizon"])
    unchanged = j.model != "stl_ridge_direct" if args.override else j.model.notna()
    iid_check = float(np.nanmax(np.abs(np.r_[(j.ci_iid_low - j.alpha_ci_low)[unchanged], (j.ci_iid_high - j.alpha_ci_high)[unchanged]])))

    g = t.groupby("model")
    summary = {
        "source": tag,
        "iid_ci_max_abs_diff_vs_v1_master": iid_check,
        "collapse_point_estimate": g.alpha.apply(lambda a: int((a < 0.5).sum())).to_dict(),
        "entirely_below_0.5": {k: g[f"{k}_entirely_below_0.5"].sum().astype(int).to_dict() for k in ("iid", "block", "block30")},
        "crosses_0.5": {k: g[f"{k}_crosses_0.5"].sum().astype(int).to_dict() for k in ("iid", "block", "block30")},
        "median_width_ratio_block_vs_iid": g.width_ratio_block_vs_iid.median().round(3).to_dict(),
        "block_length_range": [int(t.block_length.min()), int(t.block_length.max())],
    }
    (args.out_dir / "alpha_ci_block_bootstrap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
