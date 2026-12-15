#!/usr/bin/env python3
"""Paper A P4 task 1.3: evaluate frozen predictions on common SARIMA support."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy


KEY = ["dataset", "horizon", "origin_date", "date"]
CELL = ["dataset", "model", "horizon"]
MODELS = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct"]
BASELINE = "persistence"
EXPECTED_SHA256 = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_predictions(path: Path) -> pd.DataFrame:
    if sha256(path) != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 differs from the frozen input: {path}")
    rows = pd.read_csv(path, parse_dates=["origin_date", "date"])
    if rows[KEY + ["model"]].isna().any().any():
        raise ValueError("Incomplete forecast keys")
    if set(rows["model"]) != set(MODELS + [BASELINE]):
        raise ValueError("Unexpected model roster")
    if rows.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate forecast keys within a model")
    if not np.isfinite(rows[["y_true", "y_pred"]]).all().all():
        raise ValueError("Non-finite observations or predictions")
    if not ((rows["date"] - rows["origin_date"]).dt.days == rows["horizon"]).all():
        raise ValueError("Forecast keys violate calendar-day horizons")
    return rows


def common_rows(rows: pd.DataFrame) -> pd.DataFrame:
    wide = rows.pivot(index=KEY, columns="model", values="y_pred")
    common = wide.dropna(subset=MODELS + [BASELINE]).sort_index()
    paired = rows.set_index(KEY).loc[common.index]
    observations = paired.groupby(level=KEY)["y_true"].agg(["min", "max"])
    # Both generators serialize the same observations; allow rounding only.
    if not np.allclose(observations["min"], observations["max"], rtol=0, atol=1e-10):
        raise ValueError("Models disagree on the verifying observation")
    common = common.copy()
    common["y_true"] = paired.loc[paired["model"].eq(BASELINE), "y_true"]
    return common.reset_index()


def score(common: pd.DataFrame, dm) -> pd.DataFrame:
    records = []
    for (dataset, horizon), group in common.groupby(["dataset", "horizon"]):
        y = group["y_true"].to_numpy()
        loss_base = (y - group[BASELINE].to_numpy()) ** 2
        rmse_base = np.sqrt(loss_base.mean())
        var_y = np.var(y)
        origin_steps = group["origin_date"].diff().dt.days.dropna()
        for model in MODELS:
            pred = group[model].to_numpy()
            loss = (y - pred) ** 2
            rmse = np.sqrt(loss.mean())
            stat, p_value = dm._dm_hln(loss_base - loss, int(horizon))
            records.append({
                "dataset": dataset,
                "model": model,
                "horizon": horizon,
                "n_common": len(group),
                "origin_first": group["origin_date"].min().date(),
                "origin_last": group["origin_date"].max().date(),
                "origin_step_min_days": origin_steps.min(),
                "origin_step_median_days": origin_steps.median(),
                "origin_step_max_days": origin_steps.max(),
                "rmse_persistence": rmse_base,
                "rmse_model": rmse,
                "skill": 1 - rmse / rmse_base if rmse_base > 0 else np.nan,
                "alpha": np.var(pred) / var_y if var_y > 0 else np.nan,
                "dm_stat": stat,
                "dm_pval_raw": p_value,
            })
    scores = pd.DataFrame(records)
    scores["dm_pval_bh"] = scores.groupby("dataset")["dm_pval_raw"].transform(dm._bh_adjust)
    scores["dm_better"] = scores["dm_pval_bh"].lt(0.05) & scores["dm_stat"].gt(0)
    scores["dm_worse"] = scores["dm_pval_bh"].lt(0.05) & scores["dm_stat"].lt(0)
    scores["collapse"] = scores["alpha"].lt(0.5)
    return scores.sort_values(CELL)


def compare_frozen(scores: pd.DataFrame, rows: pd.DataFrame, variance_path: Path,
                   dm_path: Path) -> pd.DataFrame:
    variance = pd.read_csv(variance_path, usecols=CELL + ["n", "skill", "alpha"])
    native = rows.groupby(CELL).size().rename("n_native").reset_index()
    variance = variance.merge(native, on=CELL, validate="one_to_one")
    if not variance["n"].eq(variance["n_native"]).all():
        raise ValueError("Frozen variance table counts differ from the prediction input")
    variance = variance.drop(columns="n").rename(columns={
        "skill": "skill_frozen", "alpha": "alpha_frozen",
    })
    dm_cols = ["n_pairs", "dm_stat", "dm_pval_bh"]
    frozen_dm = pd.read_csv(dm_path, usecols=CELL + dm_cols).rename(columns={
        col: f"{col}_frozen" for col in dm_cols
    })
    result = scores.merge(variance, on=CELL, how="left", validate="one_to_one")
    result = result.merge(frozen_dm, on=CELL, how="left", validate="one_to_one")
    if result[["n_native", "n_pairs_frozen"]].isna().any().any():
        raise ValueError("Some common-support cells lack frozen comparison rows")
    result["fraction_native_retained"] = result["n_common"] / result["n_native"]
    result["skill_delta"] = result["skill"] - result["skill_frozen"]
    result["alpha_delta"] = result["alpha"] - result["alpha_frozen"]
    result["dm_better_frozen"] = result["dm_pval_bh_frozen"].lt(0.05) & result["dm_stat_frozen"].gt(0)
    result["dm_worse_frozen"] = result["dm_pval_bh_frozen"].lt(0.05) & result["dm_stat_frozen"].lt(0)
    return result


def summarize(scores: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return scores.groupby(keys).agg(
        n_cells=("n_common", "size"),
        n_min=("n_common", "min"),
        n_median=("n_common", "median"),
        n_max=("n_common", "max"),
        fraction_native_median=("fraction_native_retained", "median"),
        skill_median=("skill", "median"),
        skill_frozen_median=("skill_frozen", "median"),
        skill_delta_median=("skill_delta", "median"),
        skill_positive=("skill", lambda s: s.gt(0).sum()),
        alpha_median=("alpha", "median"),
        alpha_frozen_median=("alpha_frozen", "median"),
        alpha_delta_median=("alpha_delta", "median"),
        collapsed=("collapse", "sum"),
        dm_defined=("dm_pval_raw", "count"),
        dm_better=("dm_better", "sum"),
        dm_worse=("dm_worse", "sum"),
        dm_better_frozen=("dm_better_frozen", "sum"),
        dm_worse_frozen=("dm_worse_frozen", "sum"),
    ).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    dm_path = args.repo_root / "scripts/05_dm_significance.py"
    aggregates = args.repo_root / "evidence/paper_a/aggregates"
    frozen_variance = aggregates / "variance_retention_all_stations.csv"
    frozen_dm = aggregates / "dm_significance_all_stations.csv"

    spec = importlib.util.spec_from_file_location("paper_a_dm", dm_path)
    dm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dm)

    rows = read_predictions(args.predictions)
    common = common_rows(rows)
    scores = compare_frozen(score(common, dm), rows, frozen_variance, frozen_dm)

    expected_cells = rows.loc[rows["model"].eq("sarima"), ["dataset", "horizon"]].drop_duplicates()
    observed_cells = common[["dataset", "horizon"]].drop_duplicates()
    if len(expected_cells) != len(observed_cells):
        raise ValueError("At least one SARIMA cell has no common dates")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out_dir / "cell_metrics.csv", index=False)
    summarize(scores, ["model"]).to_csv(args.out_dir / "summary_by_model.csv", index=False)
    summarize(scores, ["model", "horizon"]).to_csv(
        args.out_dir / "summary_by_model_horizon.csv", index=False
    )
    common[KEY].to_csv(args.out_dir / "common_keys.csv", index=False)
    inputs = [args.predictions, dm_path, frozen_variance, frozen_dm]
    (args.out_dir / "input_sha256.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in inputs), encoding="utf-8"
    )
    print(f"{len(common)} common keys, {len(observed_cells)} station-horizon cells, "
          f"{len(scores)} model-station-horizon evaluations")
    print(f"Python {platform.python_version()}, numpy {np.__version__}, "
          f"pandas {pd.__version__}, scipy {scipy.__version__}")


if __name__ == "__main__":
    main()
