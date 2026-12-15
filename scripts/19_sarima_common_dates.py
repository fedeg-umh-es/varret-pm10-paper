#!/usr/bin/env python3
"""Phase 1.3 (D3): five-model comparison restricted to SARIMA's dates.

All models (and persistence) are evaluated on the intersection of
(dataset, horizon, origin_date, date) with the SARIMA rows, so skill, alpha
and DM-HLN for every model come from the same sample. BH per station
(the v1 convention, scripts/05_dm_significance.py:105), within this family.

``--override`` takes a predictions CSV (same columns as the release) whose
models replace those rows (used after task 1.4 for corrected STL+Ridge).

Outputs (evidence/paper_a/aggregates/v2/):
  common_dates_cells.csv, common_dates_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/paper_a/aggregates/v2"
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
KEYS = ["dataset", "horizon", "origin_date", "date"]


def _dm():
    spec = importlib.util.spec_from_file_location("dm05", ROOT / "scripts/05_dm_significance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(pred: Path, override: Path | None) -> tuple[pd.DataFrame, str]:
    if _sha(pred) != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    df = pd.read_csv(pred, parse_dates=["origin_date", "date"])
    tag = "v1"
    if override is not None:
        ov = pd.read_csv(override, parse_dates=["origin_date", "date"])
        models = set(ov.model)
        df = pd.concat([df[~df.model.isin(models)], ov[df.columns]], ignore_index=True)
        tag = f"v1+override({','.join(sorted(models))};sha256={_sha(override)[:12]})"
    return df, tag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--override", type=Path)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    dm = _dm()
    df, tag = load(args.predictions, args.override)

    sar = df[df.model == "sarima"][KEYS]
    com = df.merge(sar, on=KEYS, how="inner")
    pers = com[com.model == "persistence"][KEYS + ["y_true", "y_pred"]].rename(columns={"y_pred": "y_pers", "y_true": "y_true_p"})
    rows = []
    for m, g in com[com.model != "persistence"].groupby("model"):
        x = g.merge(pers, on=KEYS, how="inner")
        if not np.allclose(x.y_true, x.y_true_p):
            raise SystemExit(f"y_true mismatch for {m}")
        for (ds, h), c in x.groupby(["dataset", "horizon"], sort=True):
            c = c.sort_values("origin_date")
            em, ep = (c.y_true - c.y_pred) ** 2, (c.y_true - c.y_pers) ** 2
            stat, p = dm._dm_hln((ep - em).to_numpy(float), int(h))
            rows.append({
                "dataset": ds, "model": m, "horizon": int(h), "n": len(c),
                "skill": 1 - np.sqrt(em.mean()) / np.sqrt(ep.mean()),
                "alpha": float(c.y_pred.var(ddof=0) / c.y_true.var(ddof=0)),
                "dm_stat": stat, "dm_pval_raw": p,
            })
    t = pd.DataFrame(rows)
    t["dm_pval_bh"] = np.nan
    for _, idx in t.groupby("dataset").groups.items():
        t.loc[idx, "dm_pval_bh"] = dm._bh_adjust(t.loc[idx, "dm_pval_raw"])
    t["dm_significant"] = t.dm_pval_bh < 0.05
    t["dm_direction"] = np.select([t.dm_significant & (t.dm_stat > 0), t.dm_significant & (t.dm_stat < 0)],
                                  ["model_better", "model_worse"], "not_significant")
    t["collapse"] = t.alpha < 0.5
    t["low_sample"] = t.n < 30
    t["source"] = tag
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out_dir / "common_dates_cells.csv", index=False)

    s = t.groupby("model").agg(
        cells=("n", "size"), median_n=("n", "median"), min_n=("n", "min"),
        median_skill=("skill", "median"), median_alpha=("alpha", "median"),
        collapse_cells=("collapse", "sum"), positive_skill_cells=("skill", lambda v: int((v > 0).sum())),
        dm_better=("dm_direction", lambda v: int((v == "model_better").sum())),
        dm_worse=("dm_direction", lambda v: int((v == "model_worse").sum())),
        dm_nan=("dm_pval_raw", lambda v: int(v.isna().sum())),
        low_sample_cells=("low_sample", "sum"),
    ).round(4)
    summary = {"source": tag, "by_model": {m: {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for m, r in s.iterrows()}}
    (args.out_dir / "common_dates_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(s.to_string())


if __name__ == "__main__":
    main()
