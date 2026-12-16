#!/usr/bin/env python3
"""Sensitivity of Paper A results to three defects found in the v2 pipeline review.

The review of ``scripts/run_all_stations_v2.sh`` found three code paths whose
behaviour differs from the description in the manuscript:

A. Seasonal naive (``SeasonalPersistenceModel``) indexes the gap-free series,
   so "one week earlier" means seven observations earlier, not seven days.
B. P75/P90 exceedance thresholds (``scripts/03_exceedance_analysis.py``) are
   percentiles of the verification targets present in the prediction table up
   to each origin, not of the observed series.
C. SARIMA (``scripts/02_generate_sarima_predictions.py``) is fitted on the
   gap-free series, so its weekly period and forecast steps count observations,
   not calendar days.

This script measures how much each defect changes the reported numbers. It
reads only archived evidence and does not modify it:

- the row-level release asset ``predictions_all_stations.csv``
  (tag ``paper-a-row-level-evidence-v1``; SHA-256 checked below);
- the four-comparator exceedance table in
  ``evidence/paper_a/four_model_revision``;
- the three raw daily series tracked in ``data/raw/`` (Elx-Agroalimentari,
  Valencia-Vivers, Zarra-EMEP). The raw series of the other 14 stations are not
  in the repository, so checks that need the full calendar series (B2, C) are
  limited to these three stations.

Outputs go to ``audit/p5_v2_pipeline_sensitivity`` (or ``--out-dir``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
RETAINED = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "persistence"]
RAW_SERIES = {
    "e1_rr_daily": ROOT / "data/raw/pm10_daily.csv",
    "e1_rr_valencia_vivers": ROOT / "data/raw/pm10_valencia_vivers.csv",
    "e1_rr_zarra_emep": ROOT / "data/raw/pm10_zarra_emep.csv",
}
EXCEEDANCE_EVIDENCE = ROOT / "evidence/paper_a/four_model_revision/exceedance_all_stations.csv"
MIN_HISTORY = 365
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL = (1, 0, 1, 7)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXC = _load_module("exc03", ROOT / "scripts/03_exceedance_analysis.py")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_calendar(path: Path) -> pd.Series:
    """Raw series on a daily calendar, NaN on missing days (as in scripts 01/02)."""
    raw = pd.read_csv(path, parse_dates=["date"])[["date", "pm10"]]
    raw = raw.sort_values("date").drop_duplicates("date")
    s = raw.set_index("date")["pm10"].astype(float)
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))


def observed_series(rows: pd.DataFrame) -> pd.Series:
    """Observations known from the row-level table: targets and persistence origins."""
    a = rows[["date", "y_true"]].rename(columns={"y_true": "pm10"})
    pers = rows[rows.model == "persistence"]
    b = pers[["origin_date", "y_pred"]].rename(columns={"origin_date": "date", "y_pred": "pm10"})
    obs = pd.concat([a, b], ignore_index=True).dropna()
    spread = obs.groupby("date")["pm10"].agg(lambda s: s.max() - s.min())
    if (spread > 1e-9).any():
        raise ValueError("Inconsistent observations for the same date")
    return obs.groupby("date")["pm10"].first().sort_index()


def rmse(e) -> float:
    e = np.asarray(e, dtype=float)
    return float(np.sqrt(np.mean(e**2)))


def alpha(y_true, y_pred) -> float:
    vt = float(np.var(np.asarray(y_true, dtype=float), ddof=0))
    vp = float(np.var(np.asarray(y_pred, dtype=float), ddof=0))
    return vp / vt if vt > 0 else np.nan


# ---------------------------------------------------------------- A: seasonal naive
def check_seasonal_naive(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, lag_rows = [], []
    for dataset, g in d.groupby("dataset"):
        obs = observed_series(g)
        sn = g[g.model == "seasonal_naive"]
        cal = obs.reindex(sn["date"] - pd.Timedelta(days=7)).to_numpy()
        known = ~np.isnan(cal)
        equal = np.isclose(sn["y_pred"].to_numpy(), cal, rtol=0, atol=1e-9) & known
        rows.append({
            "dataset": dataset,
            "n_rows": len(sn),
            "n_calendar_value_known": int(known.sum()),
            "n_equal_calendar_value": int(equal.sum()),
            "share_equal_among_known": float(equal.sum() / known.sum()) if known.sum() else np.nan,
        })
        if dataset in RAW_SERIES:
            raw = raw_calendar(RAW_SERIES[dataset])
            origins = pd.DatetimeIndex(sorted(g.loc[g.model == "persistence", "origin_date"].unique()))
            full_week = np.array([raw.loc[o - pd.Timedelta(days=6):o].notna().sum() == 7 for o in origins])
            obs_2020 = raw.loc["2020-01-01":"2024-12-31"].dropna().index
            full_week_all = np.array([raw.loc[o - pd.Timedelta(days=6):o].notna().sum() == 7 for o in obs_2020])
            lag_rows.append({
                "dataset": dataset,
                "evaluated_origins": len(origins),
                "evaluated_origins_with_7_observed_days": int(full_week.sum()),
                "observed_days_2020_2024": len(obs_2020),
                "observed_days_with_gap_in_previous_week": int((~full_week_all).sum()),
            })
    return pd.DataFrame(rows), pd.DataFrame(lag_rows)


# ---------------------------------------------------------------- B: thresholds
def summarise_exceedance(table: pd.DataFrame, label: str) -> pd.DataFrame:
    t = table[table.model.isin(RETAINED) & table.threshold_type.isin(["p75", "p90"])]
    out = t.groupby(["model", "threshold_type"]).agg(
        mean_recall=("recall", "mean"),
        mean_flag_rate=("flag_rate", "mean"),
        mean_base_rate=("base_rate", "mean"),
        mean_threshold=("threshold_value", "mean"),
        n_cells=("recall", "size"),
    ).reset_index()
    out.insert(0, "variant", label)
    return out


def exceedance_with_thresholds(g: pd.DataFrame, thresholds: pd.Series, dataset: str) -> pd.DataFrame:
    """Event metrics when the per-origin threshold is given explicitly."""
    rows = []
    df = g.copy()
    df["threshold_value"] = thresholds.reindex(df["origin_date"]).to_numpy()
    df = df.dropna(subset=["threshold_value"])
    for (model, horizon), grp in df.groupby(["model", "horizon"]):
        m = EXC._event_metrics(grp["y_true"].to_numpy(float), grp["y_pred"].to_numpy(float),
                               grp["threshold_value"].to_numpy(float))
        rows.append({"dataset": dataset, "model": model, "horizon": int(horizon),
                     "threshold_value": float(grp["threshold_value"].mean()), **m})
    return pd.DataFrame(rows)


def check_thresholds(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    evidence = pd.read_csv(EXCEEDANCE_EVIDENCE)
    reproduced, restricted, raw_based, raw_baseline, history_rows = [], [], [], [], []
    for dataset, g in d.groupby("dataset"):
        # B0: archived method on the archived station table (all models, as in the v2 run).
        g03 = g.assign(origin_date=g.origin_date.dt.strftime("%Y-%m-%d"), date=g.date.dt.strftime("%Y-%m-%d"))
        b0 = EXC.build_exceedance_table(g03)
        reproduced.append(b0)

        history = EXC._observed_history(g03)
        origins = pd.DatetimeIndex(sorted(g.origin_date.unique()))
        n_hist = pd.Series(np.searchsorted(history.index.values, origins.values, side="right"), index=origins)
        base_rows = g[g.model == "persistence"]
        nh = n_hist.reindex(base_rows.origin_date).to_numpy()
        history_rows.append({
            "dataset": dataset,
            "persistence_rows": len(base_rows),
            "rows_history_lt_30": int((nh < 30).sum()),
            "rows_history_lt_365": int((nh < MIN_HISTORY).sum()),
            "median_history": float(np.median(nh)),
            "first_origin_history": int(n_hist.iloc[0]),
        })

        # B1: the archived per-origin thresholds, kept only for origins whose
        # threshold history has at least MIN_HISTORY values.
        keep = n_hist[n_hist >= MIN_HISTORY].index
        g1 = g[g.origin_date.isin(keep)]
        if not g1.empty:
            for ttype, q in (("p75", 75.0), ("p90", 90.0)):
                thr = pd.Series([EXC._history_percentile(history, o, q) for o in keep], index=keep)
                restricted.append(exceedance_with_thresholds(g1, thr, dataset).assign(threshold_type=ttype))

        # B2: thresholds from the raw observed series up to the origin (3 stations).
        if dataset in RAW_SERIES:
            raw = raw_calendar(RAW_SERIES[dataset]).dropna()
            for ttype, q in (("p75", 75.0), ("p90", 90.0)):
                thr = pd.Series([float(np.percentile(raw.loc[:o].to_numpy(), q)) for o in origins], index=origins)
                raw_based.append(exceedance_with_thresholds(g, thr, dataset).assign(threshold_type=ttype))
            raw_baseline.append(b0)

    rep = pd.concat(reproduced, ignore_index=True)
    keys = ["dataset", "model", "horizon", "threshold_type"]
    cmp = evidence.merge(rep, on=keys, suffixes=("_evidence", "_reproduced"))
    diffs = {c: float((cmp[f"{c}_evidence"] - cmp[f"{c}_reproduced"]).abs().max())
             for c in ["threshold_value", "recall", "flag_rate", "base_rate"]}
    repro_check = pd.DataFrame([{
        "evidence_rows": len(evidence), "matched_rows": len(cmp),
        **{f"max_abs_diff_{k}": v for k, v in diffs.items()},
    }])

    summary = pd.concat([
        summarise_exceedance(rep, "B0_archived_method_17_stations"),
        summarise_exceedance(pd.concat(restricted, ignore_index=True), f"B1_history_ge_{MIN_HISTORY}_17_stations"),
        summarise_exceedance(pd.concat(raw_baseline, ignore_index=True), "B0_archived_method_3_raw_stations"),
        summarise_exceedance(pd.concat(raw_based, ignore_index=True), "B2_raw_series_thresholds_3_raw_stations"),
    ], ignore_index=True)
    return {"repro": repro_check, "summary": summary, "history": pd.DataFrame(history_rows)}


# ---------------------------------------------------------------- C: SARIMA
def _fit_forecast(y: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL,
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
    return np.asarray(res.get_forecast(7).predicted_mean, dtype=float)


def _sarima_origin(raw: pd.Series, origin: pd.Timestamp) -> dict:
    upto = raw.loc[:origin]
    collapsed = upto.dropna().to_numpy(dtype=float)
    calendar = upto.loc[upto.first_valid_index():].to_numpy(dtype=float)
    out = {"origin_date": origin,
           "gap_days_previous_week": int(upto.iloc[-7:].isna().sum()),
           "gap_days_previous_28": int(upto.iloc[-28:].isna().sum())}
    try:
        out["collapsed"] = _fit_forecast(collapsed)
    except Exception as exc:  # pragma: no cover - logged in output
        out["collapsed_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["calendar"] = _fit_forecast(calendar)
    except Exception as exc:  # pragma: no cover
        out["calendar_error"] = f"{type(exc).__name__}: {exc}"
    return out


def check_sarima(d: pd.DataFrame, n_jobs: int) -> dict[str, pd.DataFrame]:
    row_tables, origin_tables = [], []
    for dataset, path in RAW_SERIES.items():
        raw = raw_calendar(path)
        s = d[(d.dataset == dataset) & (d.model == "sarima")].copy()
        origins = sorted(s.origin_date.unique())
        fits = Parallel(n_jobs=n_jobs)(delayed(_sarima_origin)(raw, pd.Timestamp(o)) for o in origins)
        fit_map = {f["origin_date"]: f for f in fits}
        origin_tables.append(pd.DataFrame([{
            "dataset": dataset, "origin_date": f["origin_date"],
            "gap_days_previous_week": f["gap_days_previous_week"],
            "gap_days_previous_28": f["gap_days_previous_28"],
            "collapsed_error": f.get("collapsed_error", ""), "calendar_error": f.get("calendar_error", ""),
        } for f in fits]))
        s["y_persistence"] = raw.reindex(s.origin_date).to_numpy()
        s["y_pred_reproduced"] = [fit_map[o]["collapsed"][h - 1] if "collapsed" in fit_map[o] else np.nan
                                  for o, h in zip(s.origin_date, s.horizon)]
        s["y_pred_calendar"] = [fit_map[o]["calendar"][h - 1] if "calendar" in fit_map[o] else np.nan
                                for o, h in zip(s.origin_date, s.horizon)]
        s["gap_days_previous_week"] = [fit_map[o]["gap_days_previous_week"] for o in s.origin_date]
        row_tables.append(s)
    rows = pd.concat(row_tables, ignore_index=True)
    if rows["y_persistence"].isna().any():
        raise ValueError("SARIMA origin without an observed value in the raw series")

    cells = []
    for (dataset, h), g in rows.groupby(["dataset", "horizon"]):
        g = g.dropna(subset=["y_pred_reproduced", "y_pred_calendar"])
        r_p = rmse(g.y_true - g.y_persistence)
        rec = {"dataset": dataset, "horizon": int(h), "n_pairs": len(g),
               "n_pairs_gap_in_previous_week": int((g.gap_days_previous_week > 0).sum())}
        for label, col in (("archived", "y_pred"), ("reproduced", "y_pred_reproduced"), ("calendar", "y_pred_calendar")):
            rec[f"skill_{label}"] = 1 - rmse(g.y_true - g[col]) / r_p
            rec[f"alpha_{label}"] = alpha(g.y_true, g[col])
        rec["max_abs_diff_archived_vs_reproduced"] = float((g.y_pred - g.y_pred_reproduced).abs().max())
        rec["max_abs_diff_archived_vs_calendar"] = float((g.y_pred - g.y_pred_calendar).abs().max())
        cells.append(rec)
    return {"cells": pd.DataFrame(cells), "origins": pd.concat(origin_tables, ignore_index=True)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path,
                    default=ROOT / "outputs/p4_climatology_baseline/input/predictions_all_stations.csv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "audit/p5_v2_pipeline_sensitivity")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--skip-sarima", action="store_true")
    args = ap.parse_args()

    digest = sha256(args.predictions)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: {digest}")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    inputs = [args.predictions, EXCEEDANCE_EVIDENCE, *RAW_SERIES.values()]
    (out / "input_sha256.txt").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name}\n" for p in inputs))

    d = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    d = d[d.model.isin(RETAINED + ["stl_ridge_direct"])]

    sn, lags = check_seasonal_naive(d)
    sn.to_csv(out / "A_seasonal_naive_alignment.csv", index=False)
    lags.to_csv(out / "A_complete_week_filter_raw_stations.csv", index=False)
    print(sn[["n_rows", "n_calendar_value_known", "n_equal_calendar_value"]].sum())

    b = check_thresholds(d)
    b["repro"].to_csv(out / "B0_reproduction_check.csv", index=False)
    b["history"].to_csv(out / "B_threshold_history_length.csv", index=False)
    b["summary"].to_csv(out / "B_exceedance_summary.csv", index=False)
    print(b["repro"].T)

    if not args.skip_sarima:
        c = check_sarima(d, args.n_jobs)
        c["cells"].to_csv(out / "C_sarima_calendar_cells.csv", index=False)
        c["origins"].to_csv(out / "C_sarima_origin_gaps.csv", index=False)
        print(c["cells"].describe().T)


if __name__ == "__main__":
    main()
