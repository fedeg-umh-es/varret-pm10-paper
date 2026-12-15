#!/usr/bin/env python3
"""Phase 0 verification of the critical-review findings for Paper A (EMS).

Read-only with respect to existing evidence: it reads the published row-level
release asset (``paper-a-row-level-evidence-v1``), the v1 aggregate tables, the
manuscript sources and selected code files, and writes a separate set of
verification tables to ``evidence/paper_a/phase0/``.

Nothing here alters v1 aggregates, the release, or the manuscript.

Usage
-----
    python -I scripts/16_phase0_verification.py --predictions /path/to/predictions_all_stations.csv

The script is deterministic (no random draws).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
EXPECTED_ROWS = 895_737
AGG_DIR = ROOT / "evidence" / "paper_a" / "aggregates"
DEFAULT_OUT = ROOT / "evidence" / "paper_a" / "phase0"
KEYS = ["dataset", "model", "horizon"]
ROW_KEYS = ["dataset", "horizon", "origin_date", "date"]
EVAL_MODELS = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct"]

# Code anchors: (finding, file, regex, what the matched line documents).
CODE_ANCHORS = [
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"^LAGS = ", "lag set of direct models"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"^MIN_TRAIN_ROWS = ", "minimum training rows"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"Ridge\(alpha=", "Ridge hyperparameters"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"HistGradientBoostingRegressor\(", "HGB hyperparameters"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"SeasonalPersistenceModel\(season_length", "seasonal naive period"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"STLRidgeForecaster\(season_length", "STL+Ridge configuration"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r"SarimaForecaster\(order=", "SARIMA order"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'train = complete\[complete\["target_date"\] <= origin\]', "expanding training window (direct models)"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'train_daily = daily\[\(daily\["date"\] <= origin\)', "expanding training window (series models)"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'y_origin = float\(test.iloc\[0\]\["lag_0"\]\)', "persistence = last observed value at origin"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'"--start-year", type=int, default=', "first origin year"),
    ("H5", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'"--end-year", type=int, default=', "last origin year"),
    ("H3", "scripts/01_generate_e1_rr_lags_only_predictions.py", r'"--sarima-origin-step",', "SARIMA origin subsampling flag (default on following lines)"),
    ("H3", "scripts/02_generate_sarima_predictions.py", r'"--origin-step", type=int, default=', "SARIMA standalone origin step"),
    ("H3", "scripts/02_generate_sarima_predictions.py", r'return daily.dropna\(subset=\["pm10"\]\)\["date"\]', "SARIMA standalone origins: all observed dates (no year filter)"),
    ("H4", "src/models/stl_ridge.py", r"residual = y - stl.seasonal", "residual keeps trend/level"),
    ("H4", "src/models/stl_ridge.py", r"seasonal_pred = float\(self._raw.loc", "raw value (with level) added back"),
    ("H7", "src/diagnostics/variance.py", r"idx  = rng.integers\(0, n, size=n\)", "i.i.d. (non-block) bootstrap of alpha"),
    ("H7", "src/diagnostics/variance.py", r'near_ideal_flag"\] = ', "near-ideal flag definition in code"),
    ("H7", "scripts/07_murphy_decomposition.py", r"irreducible_sq = ", "'irreducible' label of (1-rho^2) var term"),
    ("N1", "src/models/seasonal_persistence.py", r"index = -\(self.season_length - step\)", "seasonal naive uses y(t+h-7)"),
    ("N2", "scripts/03_exceedance_analysis.py", r"train = history\[history.index <= origin_date\]", "P75/P90 from expanding history of y_true in predictions table"),
    ("N2", "scripts/03_exceedance_analysis.py", r"history = _observed_history\(dataset_df\)", "history built from all model rows of the dataset"),
    ("N3", "scripts/05_dm_significance.py", r'for dataset, idx in table.groupby\("dataset"\)', "BH family = one station (all models x horizons)"),
    ("N3", "scripts/05_dm_significance.py", r"for lag in range\(1, horizon\):", "HAC: rectangular kernel, h-1 lags"),
    ("N3", "scripts/05_dm_significance.py", r"t.cdf\(abs\(dm_hln\), df=n - 1\)", "two-sided p-value, t(n-1)"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["origin_date", "date"])
    df["horizon"] = df["horizon"].astype(int)
    return df


def cell_stats(y: np.ndarray, f: np.ndarray) -> dict:
    so, sf = y.std(), f.std()
    rho = float(np.corrcoef(y, f)[0, 1]) if sf > 0 and so > 0 else np.nan
    mse = float(np.mean((f - y) ** 2))
    bias_sq = float((f.mean() - y.mean()) ** 2)
    cond_sq = float((sf - rho * so) ** 2) if np.isfinite(rho) else np.nan
    resid_sq = float((1 - rho**2) * so**2) if np.isfinite(rho) else np.nan
    alpha = float(sf**2 / so**2) if so > 0 else np.nan
    delta = float((sf - rho * so) / so) if np.isfinite(rho) else np.nan
    return {
        "n": len(y),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mean_true": float(y.mean()),
        "mean_bias": float(f.mean() - y.mean()),
        "std_true": float(so),
        "std_pred": float(sf),
        "rho": rho,
        "rho2": rho**2 if np.isfinite(rho) else np.nan,
        "delta": delta,
        "alpha": alpha,
        "identity_err": abs((rho + delta) ** 2 - alpha) if np.isfinite(rho) else np.nan,
        "share_uncond_bias": bias_sq / mse if mse > 0 else np.nan,
        "share_cond_bias": cond_sq / mse if mse > 0 else np.nan,
        "share_residual": resid_sq / mse if mse > 0 else np.nan,
    }


def per_cell(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m, h), g in df.groupby(KEYS, sort=True):
        r = cell_stats(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
        rows.append({"dataset": ds, "model": m, "horizon": h, **r})
    cells = pd.DataFrame(rows)
    pers = cells[cells.model == "persistence"][["dataset", "horizon", "rmse"]].rename(columns={"rmse": "rmse_persistence_full"})
    cells = cells.merge(pers, on=["dataset", "horizon"], how="left")
    # Skill vs full-sample persistence (valid for the 4 non-SARIMA models; SARIMA rows are a subset).
    cells["skill_vs_persistence_full"] = 1 - cells["rmse"] / cells["rmse_persistence_full"]
    # Optimistic climatology proxy: RMSE of the test-sample mean equals std_true.
    cells["skill_vs_testmean"] = 1 - cells["rmse"] / cells["std_true"]
    return cells


def observed_series(df: pd.DataFrame) -> pd.Series:
    obs = df[["dataset", "date", "y_true"]].dropna().drop_duplicates(["dataset", "date"])
    return obs.set_index(["dataset", "date"])["y_true"].sort_index()


def expanding_climatology_skill(df: pd.DataFrame, eval_from: str = "2021-01-01") -> pd.DataFrame:
    """Proxy climatology: mean of row-level observations with date <= origin.

    Row-level y_true starts in 2020, so pre-2020 history is unavailable here;
    evaluation is restricted to origins >= eval_from to give >= 1 year of history.
    This is a sizing proxy, not the Phase-1 climatology baseline.
    """
    pers = df[df.model == "persistence"][["dataset", "date", "y_true"]].drop_duplicates(["dataset", "date"])
    pers = pers.sort_values(["dataset", "date"])
    pers["clim"] = pers.groupby("dataset")["y_true"].transform(lambda s: s.expanding().mean())
    clim = pers.rename(columns={"date": "origin_date"})[["dataset", "origin_date", "clim"]]
    x = df.merge(clim, on=["dataset", "origin_date"], how="left")
    x = x[(x.origin_date >= pd.Timestamp(eval_from)) & x.clim.notna()]
    rows = []
    for (ds, m, h), g in x.groupby(KEYS, sort=True):
        rm = np.sqrt(np.mean((g.y_pred - g.y_true) ** 2))
        rc = np.sqrt(np.mean((g.clim - g.y_true) ** 2))
        rows.append({"dataset": ds, "model": m, "horizon": h, "n": len(g), "skill_vs_expanding_clim": 1 - rm / rc})
    return pd.DataFrame(rows)


def common_dates(df: pd.DataFrame) -> pd.DataFrame:
    sa = df[df.model == "sarima"][ROW_KEYS + ["y_true", "y_pred"]]
    others = df[df.model != "sarima"]
    com = sa.merge(others, on=ROW_KEYS, suffixes=("_sarima", ""))
    if not np.allclose(com["y_true_sarima"], com["y_true"]):
        raise ValueError("y_true mismatch between SARIMA and other models on common dates")
    rows = []
    for (ds, h), x in com.groupby(["dataset", "horizon"], sort=True):
        p = x[x.model == "persistence"]
        rp = np.sqrt(np.mean((p.y_pred - p.y_true) ** 2))
        series = {"sarima": (p.y_true_sarima.to_numpy(float), p.y_pred_sarima.to_numpy(float))}
        for m, z in x.groupby("model"):
            if m != "persistence":
                series[m] = (z.y_true.to_numpy(float), z.y_pred.to_numpy(float))
        for m, (y, f) in series.items():
            rows.append({
                "dataset": ds, "model": m, "horizon": h, "n": len(y),
                "skill": 1 - np.sqrt(np.mean((f - y) ** 2)) / rp,
                "alpha": f.var() / y.var(),
            })
    out = pd.DataFrame(rows)
    out["collapse"] = out["alpha"] < 0.5
    return out


def stl_residual_component(df: pd.DataFrame, obs: pd.Series) -> pd.DataFrame:
    """STL+Ridge minus seasonal naive = Ridge forecast of (trend + remainder).

    Valid because both add the same raw value y(t+h-7) (see code anchors H4/N1).
    """
    stl = df[df.model == "stl_ridge_direct"][ROW_KEYS + ["y_true", "y_pred"]]
    sn = df[df.model == "seasonal_naive"][ROW_KEYS + ["y_pred"]].rename(columns={"y_pred": "y_sn"})
    pe = df[df.model == "persistence"][ROW_KEYS + ["y_pred"]].rename(columns={"y_pred": "y_pers"})
    a = stl.merge(sn, on=ROW_KEYS).merge(pe, on=ROW_KEYS)
    a["resid_pred"] = a.y_pred - a.y_sn
    rows = []
    for (ds, h), g in a.groupby(["dataset", "horizon"], sort=True):
        y, r = g.y_true.to_numpy(float), g.resid_pred.to_numpy(float)
        rp = np.sqrt(np.mean((g.y_pers - g.y_true) ** 2))
        rows.append({
            "dataset": ds, "horizon": h, "n": len(g),
            "stl_mean_bias": float((g.y_pred - g.y_true).mean()),
            "station_mean_true": float(y.mean()),
            "resid_alpha": float(r.var() / y.var()),
            "resid_skill": float(1 - np.sqrt(np.mean((r - y) ** 2)) / rp),
            "resid_mean_bias": float((r - y).mean()),
        })
    return pd.DataFrame(rows)


def baseline_identities(df: pd.DataFrame, obs: pd.Series) -> dict:
    out = {}
    p = df[df.model == "persistence"]
    yo = obs.reindex(pd.MultiIndex.from_arrays([p.dataset, p.origin_date])).to_numpy()
    ok = ~np.isnan(yo)
    out["persistence_eq_y_origin_frac_of_available"] = float(np.isclose(p.y_pred.to_numpy()[ok], yo[ok]).mean())
    out["persistence_y_origin_available_frac"] = float(ok.mean())
    s = df[df.model == "seasonal_naive"]
    ys = obs.reindex(pd.MultiIndex.from_arrays([s.dataset, s.date - pd.Timedelta(days=7)])).to_numpy()
    ok = ~np.isnan(ys)
    out["seasonal_naive_eq_y_t_minus_7_frac_of_available"] = float(np.isclose(s.y_pred.to_numpy()[ok], ys[ok]).mean())
    out["seasonal_naive_y_t_minus_7_available_frac"] = float(ok.mean())
    sn7 = s[s.horizon == 7].merge(p[p.horizon == 7][ROW_KEYS + ["y_pred"]], on=ROW_KEYS, suffixes=("", "_p"))
    out["seasonal_naive_equals_persistence_at_h7_frac"] = float(np.isclose(sn7.y_pred, sn7.y_pred_p).mean())
    return out


def code_anchors() -> pd.DataFrame:
    rows = []
    for finding, rel, pattern, meaning in CODE_ANCHORS:
        path = ROOT / rel
        lines = path.read_text(encoding="utf-8").splitlines()
        hits = [i + 1 for i, line in enumerate(lines) if re.search(pattern, line)]
        rows.append({
            "finding": finding, "file": rel, "line": hits[0] if hits else np.nan,
            "n_matches": len(hits), "text": lines[hits[0] - 1].strip() if hits else "",
            "meaning": meaning,
        })
    return pd.DataFrame(rows)


def manuscript_checks(master: pd.DataFrame) -> dict:
    tex = (ROOT / "paper_a_ems.tex").read_text(encoding="utf-8")
    pkg_tex = (ROOT / "submission_package/ems/paper_a_ems.tex").read_text(encoding="utf-8")
    supp = (ROOT / "submission_package/ems/supplementary_material_ems.tex").read_text(encoding="utf-8")
    bib = (ROOT / "references.bib").read_text(encoding="utf-8")
    hl = [l for l in (ROOT / "highlights.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    title = re.search(r"\\title\{(.+?)\}\n", tex, re.S).group(1)
    supp_title = supp.splitlines()[1].lstrip("% ").strip()
    bib_keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
    hgbr = master[master.model.isin(["hgb_direct", "ridge_direct"]) & (master.horizon >= 3)]
    return {
        "root_tex_identical_to_package": tex == pkg_tex,
        "root_inputs": re.findall(r"\\input\{([^}]+)\}", tex),
        "root_missing_inputs": [f for f in re.findall(r"\\input\{([^}]+)\}", tex) if not (ROOT / f).exists()],
        "bib_entries": len(bib_keys),
        "bib_keys": bib_keys,
        "bib_mentions": {k: bool(re.search(k, bib, re.I)) for k in ["Gupta", "Kling", "double penalty", "Murphy"]},
        "bib_murphy_entries": re.findall(r"^@\w+\{(murphy[^,]*),", bib, re.M | re.I),
        "tex_mentions": {k: bool(re.search(k, tex, re.I)) for k in ["KGE", "Kling", "Gupta", "double penalty", r"\\cite\{taylor2001\}", "486", "irreducible", "bounded"]},
        "title_main": " ".join(title.replace("\\\\", " ").split()),
        "title_supplement_comment": supp_title,
        "highlights_max_len": max(len(l) for l in hl),
        "highlights": hl,
        "highlight4_check_mean_recall_h_ge_3": hgbr.groupby("model")[["recall_p75", "recall_p90", "recall_abs_50"]].mean().round(4).to_dict(),
    }


def master_checks(master: pd.DataFrame) -> dict:
    m = master.copy()
    m["dm_better"] = m.dm_significant & (m.dm_stat > 0)
    m["dm_worse"] = m.dm_significant & (m.dm_stat < 0)
    m["ci_crosses_05"] = (m.alpha_ci_low < 0.5) & (m.alpha_ci_high >= 0.5)
    g = m.groupby("model")
    return {
        "dm_better": g.dm_better.sum().astype(int).to_dict(),
        "dm_worse": g.dm_worse.sum().astype(int).to_dict(),
        "dm_pval_nan": g.dm_pval_bh.apply(lambda s: int(s.isna().sum())).to_dict(),
        "median_n": g.n.median().to_dict(),
        "median_n_pairs": g.n_pairs.median().to_dict(),
        "collapse_cells": g.collapse_flag.sum().astype(int).to_dict(),
        "near_ideal_flag_code_0.8_1.2": g.near_ideal_flag.sum().astype(int).to_dict(),
        "near_ideal_text_skill_pos_alpha_ge_0.8": m[(m.skill > 0) & (m.alpha >= 0.8)].groupby("model").size().astype(int).to_dict(),
        "alpha_max": g.alpha.max().round(4).to_dict(),
        "alpha_ci_crosses_0.5": g.ci_crosses_05.sum().astype(int).to_dict(),
        "median_skill": g.skill.median().round(4).to_dict(),
        "median_alpha": g.alpha.median().round(4).to_dict(),
        "median_skill_vp": g.skill_vp.median().round(4).to_dict(),
        "mean_recall_abs_50": g.recall_abs_50.mean().round(4).to_dict(),
        "mean_base_rate_abs_50": round(float(m.base_rate_abs_50.mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    digest = sha256(args.predictions)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: {digest} != {EXPECTED_SHA256}")
    df = load_predictions(args.predictions)
    if len(df) != EXPECTED_ROWS:
        raise SystemExit(f"Row count mismatch: {len(df)} != {EXPECTED_ROWS}")

    obs = observed_series(df)
    master = pd.read_csv(AGG_DIR / "master_diagnostic_table.csv")
    exc = pd.read_csv(AGG_DIR / "exceedance_all_stations.csv")

    cells = per_cell(df)
    # Cross-check against v1 aggregates (alpha, n; skill for non-SARIMA).
    v1 = master[KEYS + ["alpha", "skill", "n"]].rename(columns={"alpha": "alpha_v1", "skill": "skill_v1", "n": "n_v1"})
    j = v1.merge(cells, on=KEYS, how="inner")
    nonsar = j.model != "sarima"
    xcheck = {
        "max_abs_diff_alpha": float((j.alpha_v1 - j.alpha).abs().max()),
        "max_abs_diff_n": int((j.n_v1 - j.n).abs().max()),
        "max_abs_diff_skill_non_sarima": float((j.skill_v1 - j.skill_vs_persistence_full)[nonsar].abs().max()),
        "max_abs_diff_skill_sarima_vs_rowlevel_full_persistence": float((j.skill_v1 - j.skill_vs_persistence_full)[~nonsar].abs().max()),
    }

    mh = cells.groupby(["model", "horizon"])[["rho", "rho2", "alpha", "delta", "share_cond_bias", "share_uncond_bias", "skill_vs_persistence_full", "skill_vs_testmean"]].median().reset_index()
    by_model = {}
    for m, x in cells.groupby("model"):
        by_model[m] = {
            "median_share_uncond_bias": round(float(x.share_uncond_bias.median()), 4),
            "median_share_cond_bias": round(float(x.share_cond_bias.median()), 4),
            "corr_alpha_rho2": round(float(np.corrcoef(x.alpha, x.rho2)[0, 1]), 4),
        }

    clim = expanding_climatology_skill(df)
    clim_mh = clim.groupby(["model", "horizon"]).skill_vs_expanding_clim.median().unstack().round(4)
    clim_pos_h4 = clim[clim.horizon >= 4].assign(pos=lambda t: t.skill_vs_expanding_clim > 0).groupby("model").pos.mean().round(4)

    com = common_dates(df)
    com_summary = com.groupby("model").agg(median_n=("n", "median"), min_n=("n", "min"), median_skill=("skill", "median"), median_alpha=("alpha", "median"), collapse_cells=("collapse", "sum")).round(4)

    sa = df[df.model == "sarima"]
    sarima = {
        "rows": int(len(sa)),
        "origin_min": str(sa.origin_date.min().date()),
        "origin_max": str(sa.origin_date.max().date()),
        "origins_per_station": sa.groupby("dataset").origin_date.nunique().describe().round(2).to_dict(),
        "median_gap_days_between_origins": float(sa.drop_duplicates(["dataset", "origin_date"]).sort_values(["dataset", "origin_date"]).groupby("dataset").origin_date.diff().dt.days.median()),
        "n_per_cell": sa.groupby(["dataset", "horizon"]).size().describe().round(2).to_dict(),
    }
    other_origins = df[df.model == "hgb_direct"]
    design = {
        "nonsarima_origin_min": str(other_origins.origin_date.min().date()),
        "nonsarima_origin_max": str(other_origins.origin_date.max().date()),
        "nonsarima_target_max": str(other_origins.date.max().date()),
        "nonsarima_n_per_cell": other_origins.groupby(["dataset", "horizon"]).size().describe().round(2).to_dict(),
        "fold_equals_origin_date_frac": float((df.fold.astype(str) == df.origin_date.dt.strftime("%Y-%m-%d")).mean()),
    }

    stl = stl_residual_component(df, obs)
    stl_h = stl.groupby("horizon")[["stl_mean_bias", "station_mean_true", "resid_alpha", "resid_skill", "resid_mean_bias"]].median().round(4)
    stl_bias_over_mean = float((stl.stl_mean_bias / stl.station_mean_true).median())

    exc_sum = exc.groupby(["threshold_type", "model"]).recall.mean().unstack().round(4)

    anchors = code_anchors()
    summary = {
        "input": {"file": args.predictions.name, "sha256": digest, "rows": int(len(df)), "model_rows": df.model.value_counts().to_dict()},
        "design": design,
        "baseline_identities": baseline_identities(df, obs),
        "crosscheck_vs_v1_aggregates": xcheck,
        "H1_by_model": by_model,
        "H1_identity_max_abs_err": float(cells.identity_err.max()),
        "H2_expanding_clim_share_positive_h_ge_4": clim_pos_h4.to_dict(),
        "H3_sarima": sarima,
        "H3_common_dates": com_summary.to_dict(orient="index"),
        "H4_stl_median_bias_over_station_mean": round(stl_bias_over_mean, 4),
        "master_checks": master_checks(master),
        "manuscript_checks": manuscript_checks(master),
        "exceedance_mean_recall": exc_sum.to_dict(),
        "anchors_missing": anchors[anchors.n_matches == 0][["finding", "file", "meaning"]].to_dict(orient="records"),
    }

    cells.to_csv(out / "phase0_cells.csv", index=False)
    mh.round(4).to_csv(out / "phase0_model_horizon_medians.csv", index=False)
    clim_mh.reset_index().to_csv(out / "phase0_expanding_climatology_skill_medians.csv", index=False)
    com.to_csv(out / "phase0_common_dates_cells.csv", index=False)
    stl.to_csv(out / "phase0_stl_residual_component.csv", index=False)
    stl_h.reset_index().to_csv(out / "phase0_stl_by_horizon.csv", index=False)
    anchors.to_csv(out / "phase0_code_anchors.csv", index=False)
    (out / "phase0_summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
    print("\nModel x horizon medians:\n", mh.round(3).to_string(index=False))
    print("\nExpanding-climatology skill medians:\n", clim_mh.to_string())
    print("\nSTL by horizon:\n", stl_h.to_string())
    print("\nCode anchors:\n", anchors[["finding", "file", "line", "n_matches", "meaning"]].to_string(index=False))


if __name__ == "__main__":
    main()
