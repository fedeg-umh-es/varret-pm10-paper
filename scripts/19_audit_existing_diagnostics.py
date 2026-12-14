#!/usr/bin/env python3
"""Paper A P4 tasks 1.4–1.5: audit frozen predictions and diagnostics."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CELL = ["dataset", "model", "horizon"]
PREDICTIONS_HASH = "2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stl_bias(rows: pd.DataFrame, murphy: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "origin_date", "horizon", "date"]
    model_names = ["stl_ridge_direct", "seasonal_naive"]
    selected = rows.loc[rows.model.isin(model_names)]
    wide = selected.pivot(index=keys, columns="model", values="y_pred")
    observed = selected.loc[selected.model.eq(model_names[0])].set_index(keys)["y_true"]
    origins = rows.loc[rows.model.eq("persistence"), ["dataset", "origin_date", "y_pred"]]
    groups = origins.groupby(["dataset", "origin_date"])["y_pred"]
    if not groups.nunique().eq(1).all():
        raise ValueError("Persistence disagrees within a forecast origin")
    raw_history = groups.first()
    raw_source_keys = pd.MultiIndex.from_arrays([
        wide.index.get_level_values("dataset"),
        wide.index.get_level_values("date") - pd.Timedelta(days=7),
    ])
    raw_source = raw_history.reindex(raw_source_keys).to_numpy()
    # Persistence exports the observation at its own origin. This lookup independently
    # verifies the weekly analogue wherever that earlier origin was exported.
    verified = np.isfinite(raw_source)
    np.testing.assert_allclose(
        raw_source[verified], wide[model_names[1]].to_numpy()[verified], atol=1e-10, rtol=0
    )
    wide["raw_lookup_verified"] = verified
    wide["y_true"] = observed
    if wide.isna().any().any():
        raise ValueError("Incomplete pairing for the STL audit")
    wide["deseasonalized_recovered"] = wide[model_names[0]] - wide[model_names[1]]
    wide["signed_error"] = wide[model_names[0]] - wide["y_true"]
    grouped = wide.groupby(level=["dataset", "horizon"])
    result = grouped.agg(
        n=("y_true", "size"),
        raw_lookup_verified=("raw_lookup_verified", "sum"),
        observation_mean=("y_true", "mean"),
        weekly_analogue_mean=(model_names[1], "mean"),
        deseasonalized_mean=("deseasonalized_recovered", "mean"),
        prediction_mean=(model_names[0], "mean"),
        mean_signed_error=("signed_error", "mean"),
    ).reset_index()
    m = murphy.loc[murphy.model.eq(model_names[0]), ["dataset", "horizon", "bias_sq", "mse"]]
    result = result.merge(m, on=["dataset", "horizon"], validate="one_to_one")
    np.testing.assert_allclose(result.mean_signed_error**2, result.bias_sq, atol=1e-10)
    result["bias_fraction_mse"] = result.bias_sq / result.mse
    return result


def event_counts(rows: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    selected = rows.copy()
    selected["event"] = selected.y_true.gt(50)
    selected["alarm"] = selected.y_pred.gt(50)
    selected["hit"] = selected.event & selected.alarm
    result = selected.groupby(CELL).agg(
        n=("event", "size"),
        observed_events=("event", "sum"),
        alarms=("alarm", "sum"),
        hits=("hit", "sum"),
    ).reset_index()
    result["false_alarms"] = result.alarms - result.hits
    result["misses"] = result.observed_events - result.hits
    result["recall"] = result.hits / result.observed_events
    result["precision"] = result.hits / result.alarms
    result["far"] = result.false_alarms / result.alarms
    result["flag_rate"] = result.alarms / result.n
    result["base_rate"] = result.observed_events / result.n
    # Reproduce the archived F1 convention, including a missing value at 0/0.
    result["f1"] = 2 * result.precision * result.recall / (result.precision + result.recall)
    fixed = frozen.loc[frozen.threshold_type.eq("abs_50")]
    metrics = ["recall", "precision", "f1", "flag_rate", "base_rate"]
    pair = result.merge(fixed[CELL + metrics], on=CELL, suffixes=("", "_frozen"),
                        validate="one_to_one")
    if len(pair) != len(result) or len(pair) != len(fixed):
        raise ValueError("Archived and recovered threshold cells differ")
    for metric in metrics:
        result[f"{metric}_matches_frozen"] = np.isclose(
            pair[metric], pair[f"{metric}_frozen"], rtol=0, atol=1e-12, equal_nan=True
        )
    return result


def bootstrap_checks(rows: pd.DataFrame, variance: pd.DataFrame, repo_root: Path) -> pd.DataFrame:
    sys.path.insert(0, str(repo_root))
    from src.diagnostics.variance import _bootstrap_alpha_ci

    result = rows.loc[rows.model.ne("persistence")].groupby(CELL)[["y_true", "y_pred"]].apply(
        _bootstrap_alpha_ci
    ).rename("ci").reset_index()
    result[["iid_ci_low", "iid_ci_high"]] = pd.DataFrame(result.pop("ci").tolist())
    result = result.merge(variance[CELL + ["alpha_ci_low", "alpha_ci_high"]],
                          on=CELL, validate="one_to_one")
    differences = (
        result[["iid_ci_low", "iid_ci_high"]].to_numpy()
        - result[["alpha_ci_low", "alpha_ci_high"]].to_numpy()
    )
    result["max_abs_ci_delta"] = np.abs(differences).max(axis=1)
    return result


def summarize(variance: pd.DataFrame, events: pd.DataFrame, ci: pd.DataFrame) -> pd.DataFrame:
    variance = variance.assign(
        ci_below=variance.alpha_ci_high.lt(0.5),
        ci_above=variance.alpha_ci_low.gt(0.5),
        ci_includes=variance.alpha_ci_low.le(0.5) & variance.alpha_ci_high.ge(0.5),
    )
    result = variance.groupby("model").agg(
        cells=("alpha", "size"),
        ci_below_0_5=("ci_below", "sum"),
        ci_includes_0_5=("ci_includes", "sum"),
        ci_above_0_5=("ci_above", "sum"),
        skill_vp_median=("skill_vp", "median"),
    )
    thresholds = events.groupby("model").agg(
        recall_defined=("recall", "count"),
        recall_median=("recall", "median"),
        far_defined=("far", "count"),
        far_median=("far", "median"),
        flag_rate_median=("flag_rate", "median"),
        base_rate_median=("base_rate", "median"),
        alarms=("alarms", "sum"),
        observed_events=("observed_events", "sum"),
        hits=("hits", "sum"),
    )
    iid_matches = ci["max_abs_ci_delta"].le(1e-10).groupby(ci["model"]).sum()
    return result.join(iid_matches.rename("iid_ci_reproduced")).join(thresholds, how="outer").reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.predictions) != PREDICTIONS_HASH:
        raise ValueError("Unexpected frozen predictions hash")
    aggregates = args.repo_root / "evidence/paper_a/aggregates"
    variance_path = aggregates / "variance_retention_all_stations.csv"
    events_path = aggregates / "exceedance_all_stations.csv"
    murphy_path = aggregates / "murphy_decomposition_all_stations.csv"
    rows = pd.read_csv(args.predictions, parse_dates=["origin_date", "date"])
    variance = pd.read_csv(variance_path)
    np.testing.assert_allclose(variance.skill * variance.alpha, variance.skill_vp, atol=1e-12)
    bias = stl_bias(rows, pd.read_csv(murphy_path))
    events = event_counts(rows, pd.read_csv(events_path))
    ci = bootstrap_checks(rows, variance, args.repo_root)
    summary = summarize(variance, events, ci)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bias.to_csv(args.out_dir / "stl_bias_by_cell.csv", index=False)
    ci.to_csv(args.out_dir / "alpha_ci_reproduction.csv", index=False)
    events.to_csv(args.out_dir / "fixed_50_by_cell.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_model.csv", index=False)
    inputs = [
        args.predictions, variance_path, events_path, murphy_path,
        args.repo_root / "src/diagnostics/variance.py",
        args.repo_root / "src/models/stl_ridge.py",
        args.repo_root / "scripts/01_generate_e1_rr_lags_only_predictions.py",
    ]
    (args.out_dir / "input_sha256.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in inputs), encoding="utf-8"
    )
    print(f"{len(bias)} STL cells, {len(ci)} intervals and {len(events)} threshold cells audited")


if __name__ == "__main__":
    main()
