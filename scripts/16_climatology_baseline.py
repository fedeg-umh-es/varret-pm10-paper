#!/usr/bin/env python3
"""Climatological reference for Paper A (task 1.1 of docs/superprompt_plan_envio_ems.md).

Question: is the positive persistence-relative RMSE skill of the collapsed
models (HGB, Ridge, SARIMA) also positive against a climatological reference
that uses only information available at the forecast origin?

Input: the row-level release asset ``predictions_all_stations.csv``
(tag ``paper-a-row-level-evidence-v1``; SHA-256 checked below).

Climatology variants (all use observations dated <= origin only):
- ``clim_roll365``: mean of observations in (origin - 365 d, origin]; needs
  >= MIN_OBS observations. Main variant.
- ``clim_exp2020``: expanding mean of all observations from the start of the
  row-level record (2020) up to the origin.
- ``clim_exp_raw``: expanding mean from the full raw series (2017 onward), i.e.
  the same information set as the models' training window. Only for the three
  stations whose raw series are tracked in ``data/raw/``; used to check that
  the row-level variants are not biased.
- ``clim_oracle``: mean of the verifying observations of the evaluation sample.
  Not a legitimate forecast (uses the future); reported only as a reference.

The observation series is reconstructed from the persistence rows
(``y_true`` at target dates and ``y_pred`` = observation at the origin), so it
covers 2020-2024. The evaluation sample is restricted to origins >= EVAL_START
so that the rolling climatology has a full year of history. Persistence-relative
skill is recomputed on the same restricted sample for comparability.

DM tests reuse the HLN implementation and per-dataset BH adjustment of
``scripts/05_dm_significance.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"
EVAL_START = pd.Timestamp("2021-01-01")
MIN_OBS = 180
CLIM_VARIANTS = ["clim_roll365", "clim_exp2020", "clim_exp_raw", "clim_oracle"]
MODELS = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct"]
RAW_SERIES = {
    "e1_rr_daily": ROOT / "data/raw/pm10_daily.csv",
    "e1_rr_valencia_vivers": ROOT / "data/raw/pm10_valencia_vivers.csv",
    "e1_rr_zarra_emep": ROOT / "data/raw/pm10_zarra_emep.csv",
}


def _load_dm_module():
    spec = importlib.util.spec_from_file_location("dm05", ROOT / "scripts/05_dm_significance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DM = _load_dm_module()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def observed_series(pers: pd.DataFrame) -> pd.Series:
    a = pers[["date", "y_true"]].rename(columns={"y_true": "pm10"})
    b = pers[["origin_date", "y_pred"]].rename(columns={"origin_date": "date", "y_pred": "pm10"})
    obs = pd.concat([a, b], ignore_index=True).dropna()
    spread = obs.groupby("date")["pm10"].agg(lambda s: s.max() - s.min())
    if (spread > 1e-9).any():
        raise ValueError("Inconsistent observations for the same date in persistence rows")
    return obs.groupby("date")["pm10"].first().sort_index()


def raw_series(path: Path) -> pd.Series:
    raw = pd.read_csv(path, parse_dates=["date"])
    s = raw.set_index("date")["pm10"].astype(float).dropna().sort_index()
    return s[~s.index.duplicated()]


def climatologies(obs: pd.Series, origins: pd.DatetimeIndex, raw: pd.Series | None) -> pd.DataFrame:
    cs = obs.cumsum()
    cn = pd.Series(np.arange(1, len(obs) + 1), index=obs.index)
    rows = []
    for o in origins:
        upto = obs.loc[:o]
        win = upto.loc[upto.index > o - pd.Timedelta(days=365)]
        roll = win.mean() if len(win) >= MIN_OBS else np.nan
        exp = cs.loc[:o].iloc[-1] / cn.loc[:o].iloc[-1] if len(upto) >= MIN_OBS else np.nan
        exp_raw = np.nan
        if raw is not None:
            r = raw.loc[:o]
            exp_raw = r.mean() if len(r) >= MIN_OBS else np.nan
        rows.append({"origin_date": o, "clim_roll365": roll, "clim_exp2020": exp, "clim_exp_raw": exp_raw})
    return pd.DataFrame(rows)


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e**2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "audit/p4_climatology_baseline")
    args = ap.parse_args()

    digest = sha256(args.predictions)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: {digest}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    pers_all = d[d.model == "persistence"]

    cell_rows, dm_rows, raw_checks = [], [], []
    for dataset, pers in pers_all.groupby("dataset"):
        obs = observed_series(pers)
        raw = None
        if dataset in RAW_SERIES:
            raw = raw_series(RAW_SERIES[dataset])
            common = obs.index.intersection(raw.index)
            raw_checks.append({
                "dataset": dataset,
                "n_common_dates": len(common),
                "max_abs_diff": float((obs.loc[common] - raw.loc[common]).abs().max()),
                "raw_first_date": raw.index.min().date(),
            })
        origins = pd.DatetimeIndex(sorted(pers.origin_date.unique()))
        clim = climatologies(obs, origins[origins >= EVAL_START], raw)

        base = pers[pers.origin_date >= EVAL_START][["origin_date", "horizon", "date", "y_true", "y_pred"]]
        base = base.rename(columns={"y_pred": "y_pers"}).merge(clim, on="origin_date", how="inner")

        for model in MODELS:
            mrows = d[(d.dataset == dataset) & (d.model == model) & (d.origin_date >= EVAL_START)]
            if mrows.empty:
                continue
            for h, g in mrows.groupby("horizon"):
                b = base[base.horizon == h]
                m = g[["origin_date", "date", "y_true", "y_pred"]].merge(
                    b, on=["origin_date", "date"], how="inner", suffixes=("", "_b"))
                if not np.allclose(m.y_true, m.y_true_b):
                    raise ValueError(f"y_true mismatch {dataset}/{model}/h={h}")
                m = m.sort_values("origin_date")
                m["clim_oracle"] = m.y_true.mean()
                y = m.y_true.to_numpy()
                e_mod = y - m.y_pred.to_numpy()
                e_pers = y - m.y_pers.to_numpy()
                row = {
                    "dataset": dataset, "model": model, "horizon": int(h), "n": len(m),
                    "rmse_model": rmse(e_mod), "rmse_persistence": rmse(e_pers),
                    "skill_pers_sub": 1 - rmse(e_mod) / rmse(e_pers),
                    "alpha_model_sub": float(np.var(m.y_pred) / np.var(y)),
                }
                for c in CLIM_VARIANTS:
                    if m[c].isna().any():
                        continue
                    e_c = y - m[c].to_numpy()
                    row[f"rmse_{c}"] = rmse(e_c)
                    row[f"skill_vs_{c}"] = 1 - rmse(e_mod) / rmse(e_c)
                    row[f"skill_{c}_vs_pers"] = 1 - rmse(e_c) / rmse(e_pers)
                    if c in ("clim_roll365", "clim_exp_raw"):
                        stat, p = DM._dm_hln(e_c**2 - e_mod**2, int(h))
                        dm_rows.append({"dataset": dataset, "model": model, "horizon": int(h),
                                        "reference": c, "n_pairs": len(m), "dm_stat": stat,
                                        "dm_pval_raw": p})
                cell_rows.append(row)

    cells = pd.DataFrame(cell_rows)
    dm = pd.DataFrame(dm_rows)
    dm["dm_pval_bh"] = np.nan
    for _, idx in dm.groupby(["dataset", "reference"]).groups.items():
        dm.loc[idx, "dm_pval_bh"] = DM._bh_adjust(dm.loc[idx, "dm_pval_raw"])
    dm["sig_better_than_clim"] = (dm.dm_pval_bh < 0.05) & (dm.dm_stat > 0)
    dm["sig_worse_than_clim"] = (dm.dm_pval_bh < 0.05) & (dm.dm_stat < 0)
    main_dm = dm[dm.reference == "clim_roll365"][["dataset", "model", "horizon", "dm_stat",
                                                    "dm_pval_bh", "sig_better_than_clim",
                                                    "sig_worse_than_clim"]]
    cells = cells.merge(main_dm, on=["dataset", "model", "horizon"], how="left")

    def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        return df.groupby(keys).agg(
            n_cells=("skill_vs_clim_roll365", "size"),
            median_n=("n", "median"),
            median_skill_pers_sub=("skill_pers_sub", "median"),
            median_skill_vs_clim_roll365=("skill_vs_clim_roll365", "median"),
            cells_positive_vs_clim=("skill_vs_clim_roll365", lambda s: int((s > 0).sum())),
            cells_sig_better=("sig_better_than_clim", "sum"),
            cells_sig_worse=("sig_worse_than_clim", "sum"),
            median_skill_vs_clim_exp2020=("skill_vs_clim_exp2020", "median"),
            median_skill_vs_clim_oracle=("skill_vs_clim_oracle", "median"),
            median_skill_clim_roll365_vs_pers=("skill_clim_roll365_vs_pers", "median"),
        ).reset_index()

    by_model = summarise(cells, ["model"])
    by_mh = summarise(cells, ["model", "horizon"])

    raw3 = cells[cells.dataset.isin(RAW_SERIES)]
    raw_cmp = raw3.groupby(["model", "horizon"])[
        ["skill_vs_clim_roll365", "skill_vs_clim_exp2020", "skill_vs_clim_exp_raw"]].median().reset_index()

    cells.to_csv(args.out_dir / "climatology_cell_table.csv", index=False)
    dm.to_csv(args.out_dir / "dm_vs_climatology.csv", index=False)
    by_model.to_csv(args.out_dir / "summary_by_model.csv", index=False)
    by_mh.to_csv(args.out_dir / "summary_by_model_horizon.csv", index=False)
    raw_cmp.to_csv(args.out_dir / "raw_series_check_three_stations.csv", index=False)
    pd.DataFrame(raw_checks).to_csv(args.out_dir / "raw_series_consistency.csv", index=False)
    (args.out_dir / "input_sha256.txt").write_text(f"{digest}  predictions_all_stations.csv\n")

    pd.set_option("display.width", 200)
    print(pd.DataFrame(raw_checks).to_string(index=False))
    print(by_model.round(3).to_string(index=False))
    print(by_mh.round(3).to_string(index=False))
    print(raw_cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
