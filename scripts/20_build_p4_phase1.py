#!/usr/bin/env python3
"""Regenerate the decision-approved Paper A Phase 1 assets from frozen results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import false_discovery_control

from build_paper_a_four_models import (
    COLORS, HORIZONS, KEY, MODELS, NAMES, REFERENCE, export_figure,
    pd, plt, read_table, validate_grid,
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained(frame: pd.DataFrame, reference: bool = False) -> pd.DataFrame:
    models = (*MODELS, REFERENCE) if reference else MODELS
    return frame.loc[frame.model.isin(models)].copy()


def revise_bh(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    frame = frame.rename(columns={"dm_pval_bh": "dm_pval_bh_historical_five_models"})
    frame["dm_pval_bh"] = np.nan
    defined = frame.loc[frame.dm_pval_raw.notna()]
    for _, group in defined.groupby(groups):
        frame.loc[group.index, "dm_pval_bh"] = false_discovery_control(group.dm_pval_raw)
    frame["dm_better"] = frame.dm_pval_bh.lt(0.05) & frame.dm_stat.gt(0)
    frame["dm_worse"] = frame.dm_pval_bh.lt(0.05) & frame.dm_stat.lt(0)
    return frame


def sensitivity_figure(common: pd.DataFrame, clim: pd.DataFrame, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained")
    for ax, data, metric, title in (
        (axes[0], common, "skill", "Persistence · common SARIMA dates"),
        (axes[1], clim, "skill_vs_clim_roll365", "Trailing climatology · task 1.1"),
    ):
        profiles = data.groupby(["model", "horizon"], as_index=False)[metric].median()
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
        for model in MODELS:
            piece = profiles.loc[profiles.model.eq(model)]
            if piece.empty:
                continue
            ax.plot(piece.horizon, piece[metric], label=NAMES[model], color=COLORS[model],
                    marker="o", markersize=3)
        ax.set(title=title, xlabel="Forecast horizon (days)", xticks=list(HORIZONS))
    axes[0].set_ylabel("Median RMSE skill")
    axes[1].legend(loc="best", fontsize=8)
    export_figure(fig, figures / "reference_sensitivity.pdf")
    plt.close(fig)


def association_figure(diag: pd.DataFrame, figures: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    x_limit = min(1.0, float(diag.rho2.max()) * 1.07)
    ax.plot([0, x_limit], [0, x_limit], linestyle="--", color="#595959", label=r"$\alpha=\rho^2$")
    for model, group in diag.groupby("model"):
        ax.scatter(group.rho2, group.alpha, s=12, alpha=0.55, color=COLORS[model],
                   label=NAMES[model], linewidths=0)
    ax.set(xlabel=r"Squared correlation $\rho^2$", ylabel=r"Variance ratio $\alpha$",
           xlim=(0, x_limit), ylim=(0, float(diag.alpha.max()) * 1.05))
    ax.legend(ncol=2, fontsize=8)
    export_figure(fig, figures / "alpha_rho2_four_models.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    out = args.out_dir.resolve()
    tables, figures = out / "tables", out / "figures"
    evidence = root / "evidence/paper_a"
    inputs = {
        "association": root / "audit/p4_alpha_rho/alpha_rho_cell_table.csv",
        "climatology": root / "audit/p4_climatology_baseline/climatology_cell_table.csv",
        "climatology_dm": root / "audit/p4_climatology_baseline/dm_vs_climatology.csv",
        "common": root / "outputs/p4_sarima_common_support/cell_metrics.csv",
        "threshold50": root / "outputs/p4_existing_diagnostics/fixed_50_by_cell.csv",
    }
    builder = root / "scripts/build_paper_a_four_models.py"
    subprocess.run([sys.executable, str(builder), "--historical", str(evidence), "--output",
                    str(tables), "--package", str(figures), "--omit-historical-intervals"], check=True)
    diag = retained(read_table(inputs["association"]), reference=True)[
        KEY + ["alpha", "rho", "rho2", "beta_reliability", "delta", "cond_bias_share_mse"]
    ]
    np.testing.assert_allclose(diag.alpha, (diag.rho + diag.delta)**2, atol=1e-12)
    diag_summary = diag.groupby("model").agg(
        n_cells=("alpha", "size"), alpha_median=("alpha", "median"), rho_median=("rho", "median"),
        rho2_median=("rho2", "median"), beta_median=("beta_reliability", "median"),
    ).reset_index()

    common = retained(read_table(inputs["common"])).drop(columns=["dm_better", "dm_worse"])
    common = revise_bh(common, ["dataset"])
    common_summary = common.groupby("model").agg(
        n_cells=("skill", "size"), n_common_median=("n_common", "median"),
        skill_median=("skill", "median"), alpha_median=("alpha", "median"),
        dm_defined=("dm_pval_raw", "count"), dm_better=("dm_better", "sum"),
        dm_worse=("dm_worse", "sum"),
    ).reset_index()

    clim = retained(read_table(inputs["climatology"])).drop(
        columns=["dm_stat", "dm_pval_bh", "sig_better_than_clim", "sig_worse_than_clim",
                 "rmse_clim_oracle", "skill_vs_clim_oracle", "skill_clim_oracle_vs_pers"]
    )
    clim_dm = retained(read_table(inputs["climatology_dm"])).drop(
        columns=["sig_better_than_clim", "sig_worse_than_clim"]
    )
    clim_dm = revise_bh(clim_dm, ["dataset", "reference"])
    primary_clim = clim_dm.loc[clim_dm.reference.eq("clim_roll365"), KEY + ["dm_better", "dm_worse"]]
    clim = clim.merge(primary_clim, on=KEY, how="left", validate="one_to_one")
    climate_horizons = clim.groupby(["model", "horizon"]).agg(
        n_cells=("n", "size"), n_median=("n", "median"),
        skill_vs_persistence=("skill_pers_sub", "median"),
        skill_vs_climatology=("skill_vs_clim_roll365", "median"),
        climatology_skill_vs_persistence=("skill_clim_roll365_vs_pers", "median"),
        dm_better=("dm_better", "sum"), dm_worse=("dm_worse", "sum"),
    ).reset_index()
    threshold = retained(read_table(inputs["threshold50"]), reference=True)
    threshold = threshold.drop(columns=threshold.filter(regex="_matches_frozen$").columns)

    stations = set(common.dataset)
    validate_grid(common, stations, MODELS)
    validate_grid(diag, stations, (*MODELS, REFERENCE))
    validate_grid(threshold, stations, (*MODELS, REFERENCE))
    if not common.groupby(["dataset", "horizon"]).n_common.nunique().eq(1).all():
        raise ValueError("Common-support sample sizes diverge")
    published = {
        "alpha_rho_beta_by_cell.csv": diag, "alpha_rho_beta_summary.csv": diag_summary,
        "sarima_common_support.csv": common, "sarima_common_summary.csv": common_summary,
        "climatology_support.csv": clim, "climatology_dm_four_models.csv": clim_dm,
        "climatology_summary_by_horizon.csv": climate_horizons,
        "fixed_50_by_cell.csv": threshold,
    }
    for name, table in published.items():
        table.to_csv(tables / name, index=False)
    sensitivity_figure(common, clim, figures)
    association_figure(diag, figures)

    sources = [*inputs.values(), builder, Path(__file__).resolve(),
               root / "scripts/06_threshold_sensitivity.py", root / "docs/decisiones_p4.md",
               evidence / "manifests/provenance_manifest.csv"]
    assets = sorted(file for folder in (tables, figures) for file in folder.iterdir() if file.is_file())
    manifest = {
        "provenance": "Phase 1 results for author review. D2 and D3 recorded in docs/decisiones_p4.md.",
        "four_model_generator_origin": "c14620a15f5b3eac6d82fff8f983f4c74abcf260 (PR #25)",
        "source_sha256_relative_to_repo": {str(file.relative_to(root)): sha256(file) for file in sources},
        "asset_sha256_relative_to_out_dir": {str(file.relative_to(out)): sha256(file) for file in assets},
        "common_support": "Exact intersection frozen in task 1.3, which also includes historical STL+Ridge. "
                          "BH recalculated by station over the four retained models.",
        "climatology": "Task 1.1 frozen support and loss differentials. "
                       "BH recalculated by station and baseline variant over retained models.",
        "reproducibility": "python scripts/20_build_p4_phase1.py --out-dir outputs/p4_phase1",
    }
    (out / "provenance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: created {len(assets)} SHA-256 verified asset entries")


if __name__ == "__main__":
    main()
