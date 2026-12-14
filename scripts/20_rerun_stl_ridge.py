#!/usr/bin/env python3
"""Phase 1.4 (D2): re-run STL+Ridge with the corrected seasonal add-back.

Reproduces the STL+Ridge branch of
``scripts/01_generate_e1_rr_lags_only_predictions.py`` on exactly the v1
(dataset, origin, horizon) rows: ``train_daily`` = observed values dated
<= origin from the raw station series (src/data/paper_a_series.py), model
``STLRidgeForecaster(season_length=7, ridge_alpha=1.0, n_lags=7)``.
The fit depends only on the origin, so the model is fitted once per origin and
predicts all horizons (identical to refitting per horizon: the fit is
deterministic and horizon-independent).

``--mode raw`` reproduces the defective v1 add-back and is used only to verify
that this harness matches v1 (``--verify``). ``--mode component`` is the fix.

Output: CSV with the release columns, model ``stl_ridge_direct``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.paper_a_series import load_daily  # noqa: E402
from src.models.stl_ridge import STLRidgeForecaster  # noqa: E402

EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
COLS = ["dataset", "model", "fold", "origin_date", "horizon", "date", "y_true", "y_pred"]


def run_dataset(ds: str, rows: pd.DataFrame, mode: str) -> pd.DataFrame:
    daily = load_daily(ds)
    out = []
    for origin, g in rows.groupby("origin_date", sort=True):
        train_daily = daily[(daily["date"] <= origin) & daily["pm10"].notna()].copy()
        model = STLRidgeForecaster(season_length=7, ridge_alpha=1.0, n_lags=7, seasonal_addback=mode)
        model.fit(train_daily)
        for _, r in g.iterrows():
            out.append({**r[COLS[:-1]].to_dict(), "y_pred": model.predict_horizon(int(r["horizon"]))})
    return pd.DataFrame(out, columns=COLS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True, help="v1 row-level release asset")
    ap.add_argument("--mode", choices=["component", "raw"], default="component")
    ap.add_argument("--datasets", nargs="*", help="subset of datasets (default: all)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--verify", action="store_true", help="compare y_pred with v1 rows (use with --mode raw)")
    args = ap.parse_args()

    h = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    if h != EXPECTED_SHA256:
        raise SystemExit("Row-level predictions hash mismatch")
    v1 = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    v1 = v1[v1.model == "stl_ridge_direct"]
    if args.datasets:
        v1 = v1[v1.dataset.isin(args.datasets)]
    groups = list(v1.groupby("dataset", sort=True))
    parts = Parallel(n_jobs=args.n_jobs)(delayed(run_dataset)(ds, g, args.mode) for ds, g in groups)
    new = pd.concat(parts, ignore_index=True).sort_values(["dataset", "horizon", "origin_date"])
    if len(new) != len(v1):
        raise SystemExit(f"Row count {len(new)} != v1 {len(v1)}")

    out = new.copy()
    for c in ("origin_date", "date"):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Wrote {args.output} rows={len(out)} sha256={digest}")

    k = ["dataset", "horizon", "origin_date"]
    m = new.merge(v1[k + ["y_pred"]], on=k, suffixes=("", "_v1"))
    d = (m.y_pred - m.y_pred_v1).abs()
    print(f"|y_pred - v1| max={d.max():.3e} median={d.median():.3e}")
    if args.verify:
        if args.mode != "raw":
            raise SystemExit("--verify requires --mode raw")
        if not np.isclose(d.max(), 0.0, atol=1e-8):
            raise SystemExit("Harness does NOT reproduce v1")
        print("VERIFIED: harness reproduces v1 STL+Ridge predictions")
    bias = (new.y_pred - new.y_true).groupby(new.dataset).mean()
    print("mean bias by dataset (median over datasets):", round(float(bias.median()), 4))


if __name__ == "__main__":
    main()
