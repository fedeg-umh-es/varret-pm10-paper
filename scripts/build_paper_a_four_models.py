#!/usr/bin/env python3
"""Verify frozen Paper A aggregates and rebuild the four-model diagnostics."""

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ("hgb_direct", "ridge_direct", "sarima", "seasonal_naive")
REFERENCE = "persistence"
EXCLUDED = "stl_ridge_direct"
HISTORICAL = (*MODELS, EXCLUDED)
KEY = ["dataset", "model", "horizon"]
HORIZONS = range(1, 8)
N_CELLS = 119
BASE = "4a49b08b041c578ec5981dc1472125b2af0a4d59"
NAMES = dict(zip((*MODELS, REFERENCE), ("HGB", "Ridge", "SARIMA", "Seasonal naive", "Persistence")))
COLORS = dict(zip(NAMES, ("#16689e", "#c25515", "#79539c", "#227d5b", "#434950")))
MARKERS = dict(zip(NAMES, ("o", "s", "^", "D", "X")))
TABLES = {
    "variance": "variance_retention_all_stations.csv",
    "dm": "dm_significance_all_stations.csv",
    "exceedance": "exceedance_all_stations.csv",
    "murphy": "murphy_decomposition_all_stations.csv",
}
FIGURE_SOURCES = {
    "figure3_skill_profiles.pdf": "horizon_profiles.csv (skill)",
    "figure4_alpha_profiles.pdf": "horizon_profiles.csv (alpha)",
    "figure5_scatter_skill_alpha.pdf": "graphical_abstract_source.csv",
    "figure_threshold_sensitivity.pdf": "threshold_sensitivity.csv",
    "figure_exceedance_recall.pdf": "exceedance_summary.csv (recall and flag rate)",
    "figure_murphy_decomposition.pdf": "murphy_summary.csv (from murphy_cell_shares.csv)",
    "graphical_abstract.pdf": "graphical_abstract_source.csv",
    "graphical_abstract.png": "graphical_abstract_source.csv",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def validate_grid(table, stations, models, thresholds=()):
    key = [*KEY, "threshold_type"] if thresholds else KEY
    levels = (sorted(stations), models, HORIZONS)
    if thresholds:
        levels = (*levels, thresholds)
    expected = set(pd.MultiIndex.from_product(levels))
    actual = table.set_index(key).index
    require(actual.is_unique and set(actual) == expected, f"Incomplete, duplicate or unexpected keys: {key}")


def load_sources(root):
    # The historical manifest has unquoted commas in unrelated description fields.
    with (root / "manifests/provenance_manifest.csv").open(newline="") as stream:
        manifest = {row["path_in_evidence_package"]: row for row in csv.DictReader(stream)}
    tables = {}
    hashes = {}
    for kind, name in TABLES.items():
        relative = f"aggregates/{name}"
        path = root / relative
        record = manifest[relative]
        digest = sha256(path)
        require(digest == record["original_sha256"] == record["copied_sha256"], f"Source hash mismatch: {path}")
        tables[kind] = read_table(path)
        require(len(tables[kind]) == int(record["row_count"]), f"Source row count mismatch: {path}")
        hashes[relative] = digest
    stations = set(tables["variance"]["dataset"])
    require(len(stations) == 17, "Expected 17 stations")
    validate_grid(tables["variance"], stations, HISTORICAL)
    validate_grid(tables["dm"], stations, HISTORICAL)
    validate_grid(tables["murphy"], stations, (*HISTORICAL, REFERENCE))
    validate_grid(tables["exceedance"], stations, (*HISTORICAL, REFERENCE), ("abs_50", "p75", "p90"))
    return tables, hashes


def filter_models(table, includes_reference=False):
    models = (*MODELS, REFERENCE) if includes_reference else MODELS
    return table.loc[table.model.isin(models)].copy()


def bh_by_station(table):
    p = table.dm_pval_raw
    require((p.isna() | p.between(0, 1)).all(), "Invalid raw p-values")
    q = pd.Series(np.nan, index=table.index)
    for _, group in table.loc[np.isfinite(p)].groupby("dataset"):
        ordered = group.dm_pval_raw.sort_values(kind="stable")
        ranks = np.arange(1, len(ordered) + 1)
        adjusted = ordered.to_numpy() * len(ordered) / ranks
        q.loc[ordered.index] = np.minimum.accumulate(adjusted[::-1])[::-1].clip(max=1)
    return q


def dm_counts(table, q_column):
    significant = table.loc[table[q_column] < 0.05]
    require((np.isfinite(significant.dm_stat) & significant.dm_stat.ne(0)).all(), "Invalid significant DM sign")
    counts = significant.assign(improvement=significant.dm_stat.gt(0))
    counts = counts.groupby(["model", "improvement"]).size().unstack(fill_value=0)
    return counts.reindex(index=MODELS, columns=[True, False], fill_value=0).to_numpy()


def revise_dm(original):
    q = bh_by_station(original)
    np.testing.assert_allclose(q, original.dm_pval_bh, rtol=0, atol=1e-14)
    require(q.lt(0.05).equals(original.dm_significant), "Historical DM flags differ")
    revised = filter_models(original)
    missing = revised.loc[revised.dm_pval_raw.isna()]
    require(len(missing) == 18 and missing.model.eq("seasonal_naive").all(), "Unexpected missing DM tests")
    require(revised.loc[revised.dm_pval_raw.notna()].groupby("dataset").size().max() <= 28, "Unexpected BH family size")
    revised["dm_pval_bh_revised"] = bh_by_station(revised)
    revised["dm_significant_revised"] = revised.dm_pval_bh_revised.lt(0.05)
    np.testing.assert_array_equal(dm_counts(revised, "dm_pval_bh"), [(111, 0), (117, 0), (44, 0), (5, 34)])
    np.testing.assert_array_equal(dm_counts(revised, "dm_pval_bh_revised"), [(111, 0), (117, 0), (43, 0), (5, 33)])
    changed = revised.loc[revised.dm_significant.ne(revised.dm_significant_revised)].sort_values("station")
    require(list(changed[["station", "model", "horizon"]].itertuples(index=False, name=None)) ==
            [("08019043_10_M", "seasonal_naive", 2), ("daily", "sarima", 4)],
            "Unexpected DM significance changes")
    np.testing.assert_allclose(
        changed[["dm_pval_raw", "dm_pval_bh", "dm_pval_bh_revised"]],
        [(0.0352510176752571, 0.0460974846522593, 0.05009355143326009),
         (0.0353202324007178, 0.0480355160649762, 0.0529803486010767)],
        rtol=0, atol=1e-14,
    )
    require(changed.dm_stat.iloc[0] < 0 < changed.dm_stat.iloc[1], "Unexpected DM directions")
    return revised, changed


def summarise_exceedance(exceedance):
    summary = exceedance.assign(far=1 - exceedance.precision).groupby(["model", "threshold_type"]).agg(
        n_cells=("recall", "size"), recall_n=("recall", "count"), recall=("recall", "mean"),
        far_n=("far", "count"), far=("far", "mean"), flag_rate_n=("flag_rate", "count"),
        flag_rate=("flag_rate", "mean"),
    )
    p75_p90 = summary.loc[pd.IndexSlice[list(NAMES), ["p75", "p90"]], :]
    require(p75_p90[["n_cells", "recall_n", "flag_rate_n"]].eq(N_CELLS).all().all(), "Unexpected event coverage")
    for threshold, values in {
        "p75": [(26.875, 58.591, 119, 14.727), (20.968, 53.163, 119, 9.933),
                (15.594, 47.398, 100, 7.132), (32.622, 66.848, 119, 22.854),
                (40.026, 59.539, 119, 22.948)],
        "p90": [(7.433, 75.504, 115, 2.131), (5.569, 71.232, 91, 1.379),
                (6.858, 46.714, 63, 1.301), (16.361, 83.101, 119, 9.265),
                (23.819, 75.660, 119, 9.333)],
    }.items():
        actual = summary.xs(threshold, level="threshold_type").loc[list(NAMES), ["recall", "far", "far_n", "flag_rate"]]
        np.testing.assert_allclose(actual * [100, 100, 1, 100], values, rtol=0, atol=0.0005)
    defined = exceedance.loc[exceedance.threshold_type.isin(["p75", "p90"])]
    require(defined.precision.notna().equals(defined.flag_rate.gt(0)), "FAR support disagrees with case alarm rates")
    return summary.reset_index()


def summarise_diagnostics(variance, dm, exceedance):
    groups = variance.assign(
        collapse=variance.alpha.lt(0.5),
        retained=variance.alpha.ge(0.8),
        near_ideal=variance.skill.gt(0) & variance.alpha.between(0.8, 1.2),
    )
    require(groups.near_ideal.equals(variance.near_ideal_flag), "Historical near-ideal flag differs")
    core = groups.groupby("model").agg(
        median_skill=("skill", "median"), median_alpha=("alpha", "median"),
        collapse=("collapse", "sum"), retained=("retained", "sum"), near_ideal=("near_ideal", "sum"),
    ).loc[list(MODELS)]
    np.testing.assert_array_equal(core[["collapse", "retained", "near_ideal"]],
                                  [(118, 0, 0), (118, 0, 0), (110, 0, 0), (0, 117, 20)])
    core[["sig_imp", "sig_deg"]] = dm_counts(dm, "dm_pval_bh_revised")
    core = core.join(exceedance.assign(csi=exceedance.f1 / (2 - exceedance.f1), far=1 - exceedance.precision)
                     .groupby("model").agg(median_csi=("csi", "median"), median_far=("far", "median")))
    np.testing.assert_allclose(
        core[["median_skill", "median_alpha", "median_csi", "median_far"]],
        [(0.205, 0.151, 0.121, 0.647), (0.219, 0.087, 0.104, 0.595),
         (0.208, 0.095, 0.118, 0.500), (-0.026, 1.000, 0.111, 0.822)],
        rtol=0, atol=0.0005,
    )
    return core


def write_latex_table(summary, path):
    families = ("Direct ML", "Direct ML", "Statistical baseline", "Seasonal reference")
    header = r"""\begin{landscape}
\begin{table}[p]
\centering
\small
\setlength{\tabcolsep}{5pt}
\caption{Model-family diagnostic summary across 17 stations and seven horizons (119 cells per model). Collapse is defined as $\alpha<0.5$ and retained as $\alpha\geq 0.8$. Near-ideal cells require positive RMSE skill and $0.8\leq\alpha\leq1.2$. Diebold--Mariano (DM) counts use the revised within-station BH adjustment and the direction of the paired squared-loss difference versus persistence. SARIMA uses a distinct origin schedule. Median critical success index (CSI) and false alarm ratio (FAR) summarise defined cells across P75, P90 and the absolute threshold of 50\,\(\mu\)g\,m$^{-3}$. FAR is conditional on an alarm within the cell.}
\label{tab:four_model_diagnostic_summary}
\begin{tabular}{llrrrrrrrrr}
\toprule
Model & Family & Med. Skill & Med. $\alpha$ & Collapse \% & Retained \% & Near-Ideal \% & Sig. Imp & Sig. Deg & Med. CSI & Med. FAR \\
\midrule
"""
    rows = []
    for (model, row), family in zip(summary.iterrows(), families):
        percentages = [f"{100 * row[column] / N_CELLS:.1f}\\%" for column in ("collapse", "retained", "near_ideal")]
        fields = [model.replace("_", r"\_"), family, f"{row.median_skill:.3f}", f"{row.median_alpha:.3f}",
                  *percentages, str(int(row.sig_imp)), str(int(row.sig_deg)),
                  f"{row.median_csi:.3f}", f"{row.median_far:.3f}"]
        rows.append(" & ".join(fields) + r" \\")
    footer = "\n".join([r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\end{landscape}"])
    path.write_text(header + "\n".join(rows) + "\n" + footer + "\n")


def quartiles(table, by):
    values = table.groupby(by)[["alpha", "skill"]].quantile([0.25, 0.5, 0.75]).unstack()
    values.columns = [f"{metric}_{quartile}" for metric, quartile in values.columns]
    return values.reset_index()


def export_figure(fig, path):
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, dpi=220, metadata=metadata)


def plot_profiles(profiles, package):
    for metric, name, ylabel in (
        ("skill", "figure3_skill_profiles.pdf", "RMSE skill relative to persistence"),
        ("alpha", "figure4_alpha_profiles.pdf", r"Variance ratio $\alpha = \mathrm{Var}(\hat{y})/\mathrm{Var}(y)$"),
    ):
        fig, ax = plt.subplots(figsize=(7, 3.45), layout="constrained")
        if metric == "alpha":
            ax.axhspan(0, 0.5, color="#eaecef")
            ax.axhspan(0.8, 1.2, color="#e4f1e9")
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="#434950", linestyle="--", linewidth=1)
        for model in MODELS:
            data = profiles.loc[profiles.model.eq(model)]
            ax.fill_between(data.horizon, data[f"{metric}_0.25"], data[f"{metric}_0.75"],
                            color=COLORS[model], alpha=0.17, linewidth=0)
            ax.plot(data.horizon, data[f"{metric}_0.5"], label=NAMES[model], color=COLORS[model],
                    marker=MARKERS[model])
        ax.set(xlabel="Forecast horizon (days)", ylabel=ylabel, xticks=list(HORIZONS))
        ax.legend(ncol=4, loc="best")
        export_figure(fig, package / name)
        plt.close(fig)


def plot_skill_alpha(summary, package):
    fig, ax = plt.subplots(figsize=(7.1, 4), layout="constrained")
    ax.axvspan(0, 0.5, color="#eaecef")
    ax.axvspan(0.8, 1.2, color="#e4f1e9")
    ax.axvline(0.5, color="#69727e", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="#434950", linestyle="--", linewidth=0.9)
    for model in MODELS:
        row = summary.set_index("model").loc[model]
        alpha, skill = row["alpha_0.5"], row["skill_0.5"]
        ax.errorbar(alpha, skill, xerr=[[alpha - row["alpha_0.25"]], [row["alpha_0.75"] - alpha]],
                    yerr=[[skill - row["skill_0.25"]], [row["skill_0.75"] - skill]],
                    label=NAMES[model], color=COLORS[model], marker=MARKERS[model], capsize=3, linestyle="none")
    ax.set(xlim=(0, 1.21),
           xlabel=r"Variance ratio $\alpha = \mathrm{Var}(\hat{y})/\mathrm{Var}(y)$",
           ylabel=r"RMSE skill $=1-\mathrm{RMSE}_{m}/\mathrm{RMSE}_{p}$")
    ax.legend(ncol=2, loc="upper right")
    export_figure(fig, package / "figure5_scatter_skill_alpha.pdf")
    ax.set_title("Daily PM10 forecast verification")
    fig.supxlabel("Medians and interquartile ranges across 17 stations and 7 horizons per model", fontsize=9)
    export_figure(fig, package / "graphical_abstract.pdf")
    export_figure(fig, package / "graphical_abstract.png")
    plt.close(fig)


def plot_thresholds(sensitivity, package):
    fig, ax = plt.subplots(figsize=(7, 3.45), layout="constrained")
    for model in MODELS:
        data = sensitivity.loc[sensitivity.model.eq(model)]
        ax.plot(data.threshold, 100 * data.collapse_rate, label=NAMES[model], color=COLORS[model],
                marker=MARKERS[model], markersize=8 if model == "hgb_direct" else 4,
                fillstyle="none" if model == "hgb_direct" else "full")
    ax.set(xlabel=r"Low-variance threshold for $\alpha$", ylabel="Cells below threshold (%)", ylim=(-5, 106))
    ax.set_xticks(sorted(sensitivity.threshold.unique()))
    ax.legend(ncol=2, loc="center right")
    export_figure(fig, package / "figure_threshold_sensitivity.pdf")
    plt.close(fig)


def plot_exceedance(summary, package):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.9), sharey=True, layout="constrained")
    for ax, threshold in zip(axes, ("p75", "p90")):
        data = summary.loc[summary.threshold_type.eq(threshold)].set_index("model").loc[list(NAMES)]
        y = np.arange(len(data))
        ax.barh(y - 0.18, 100 * data.recall, 0.33, label="Recall", color="#16689e")
        ax.barh(y + 0.18, 100 * data.flag_rate, 0.33, label="Flag rate", color="#c25515")
        ax.set(title=threshold.upper(), xlabel="Mean across cells (%)", xlim=(0, 45),
               yticks=y, yticklabels=list(NAMES.values()))
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    export_figure(fig, package / "figure_exceedance_recall.pdf")
    plt.close(fig)


def murphy_shares(murphy):
    terms = ["bias_sq", "cond_bias_sq", "irreducible_sq"]
    np.testing.assert_allclose(murphy[terms].sum(axis=1), murphy.mse, rtol=1e-12, atol=1e-12)
    require(murphy.mse.gt(0).all(), "Cannot divide by non-positive MSE")
    shares = murphy[terms].div(murphy.mse, axis=0).rename(columns={
        "bias_sq": "unconditional_bias_share",
        "cond_bias_sq": "conditional_bias_share",
        "irreducible_sq": "decorrelation_share",
    })
    return murphy[[*KEY, "mse"]].join(shares)


def plot_murphy(summary, package):
    values = summary.set_index("model").loc[list(NAMES)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.9), sharey=True, layout="constrained",
                                     gridspec_kw={"width_ratios": [1.65, 1]})
    y = np.arange(len(values))
    for offset, field, label, color in zip((-0.23, 0, 0.23), values.columns[1:],
        ("Unconditional bias", "Conditional bias", "Lack of association"), ("#c25515", "#79539c", "#16689e")):
        left.barh(y + offset, 100 * values[field], 0.21, color=color, label=label)
    left.set(yticks=y, yticklabels=list(NAMES.values()), xlabel="Median share of MSE (%)", xlim=(0, 100))
    left.invert_yaxis()
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=9)
    right.barh(y, values.mse, 0.5, color="#434950")
    right.set_xlabel(r"Median MSE ($\mu$g m$^{-3}$)$^2$")
    export_figure(fig, package / "figure_murphy_decomposition.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True, help="Paper A evidence root")
    parser.add_argument("--output", type=Path, required=True, help="Separate directory for derived CSVs")
    parser.add_argument("--package", type=Path, required=True, help="Directory for regenerated LaTeX and figures")
    parser.add_argument("--omit-historical-intervals", action="store_true",
                        help="Omit the archived row-bootstrap intervals from the regenerated variance table")
    args = parser.parse_args()
    historical = args.historical.resolve()
    output, package = args.output.resolve(), args.package.resolve()
    protected = [historical / key for key in ("aggregates", "manifests", "metadata", "row_level", "source_tables")]
    require(output != package and all(
        target != historical and not any(target.is_relative_to(path) for path in protected)
        for target in (output, package)
    ), "Choose separate output directories outside historical source folders")

    sources, hashes = load_sources(historical)
    variance = filter_models(sources["variance"])
    if args.omit_historical_intervals:
        variance = variance.drop(columns=["alpha_ci_low", "alpha_ci_high"])
    dm, dm_changes = revise_dm(sources["dm"])
    exceedance = filter_models(sources["exceedance"], includes_reference=True)
    murphy = filter_models(sources["murphy"], includes_reference=True)
    filtered = {"variance": variance, "dm": dm, "exceedance": exceedance, "murphy": murphy}
    stations = set(variance.dataset)
    for kind, models, thresholds in [
        ("variance", MODELS, ()), ("dm", MODELS, ()), ("exceedance", tuple(NAMES), ("abs_50", "p75", "p90")),
        ("murphy", tuple(NAMES), ()),
    ]:
        validate_grid(filtered[kind], stations, models, thresholds)
    summary = summarise_diagnostics(variance, dm, exceedance)
    events = summarise_exceedance(exceedance)
    threshold_script = Path(__file__).with_name("06_threshold_sensitivity.py")
    build_sensitivity = runpy.run_path(str(threshold_script))["build_threshold_sensitivity"]
    sensitivity = build_sensitivity(variance)
    comparison = sensitivity.pivot(index="model", columns="threshold", values="n_collapsed")
    np.testing.assert_array_equal(comparison.loc[list(MODELS), [0.4, 0.5, 0.6]],
                                  [(110, 118, 119), (107, 118, 119), (107, 110, 115), (0, 0, 0)])
    require(sensitivity.n_cells.eq(N_CELLS).all(), "Unexpected threshold denominator")

    hgb_ridge = variance.loc[variance.model.isin(MODELS[:2])]
    map_counts = hgb_ridge.assign(collapsed=hgb_ridge.alpha.lt(0.5)).groupby("dataset").agg(
        n_cells=("collapsed", "size"), n_collapsed=("collapsed", "sum"),
    )
    require(map_counts.n_cells.eq(14).all() and map_counts.n_collapsed.value_counts().to_dict() == {14: 15, 13: 2},
            "ML-only station map counts differ")
    exceptions = hgb_ridge.loc[hgb_ridge.alpha.ge(0.5), ["station_name", "horizon"]]
    require(set(exceptions.itertuples(index=False, name=None)) == {("Huesca", 1), ("Barcelona Vall d'Hebron", 1)},
            "ML-only station map exceptions differ")

    profiles = quartiles(variance, ["model", "horizon"])
    scatter = quartiles(variance, ["model"])
    shares = murphy_shares(murphy)
    decomposition = shares.groupby("model")[list(shares.columns[3:])].median().reset_index()

    output.mkdir(parents=True, exist_ok=True)
    package.mkdir(parents=True, exist_ok=True)
    for kind, table in filtered.items():
        path = output / TABLES[kind]
        table.to_csv(path, index=False)
        # Compare the exported values by key, including every original column and missing value.
        original = sources[kind]
        key = [*KEY, "threshold_type"] if kind == "exceedance" else KEY
        archived_columns = original.columns.intersection(table.columns, sort=False)
        before = original[archived_columns].set_index(key)
        after = read_table(path)[archived_columns].set_index(key)
        pd.testing.assert_frame_equal(after, before.loc[after.index], check_exact=True)

    summaries = {
        "dm_significance_changes": dm_changes, "horizon_profiles": profiles,
        "graphical_abstract_source": scatter, "threshold_sensitivity": sensitivity,
        "exceedance_summary": events, "murphy_cell_shares": shares, "murphy_summary": decomposition,
        "four_model_diagnostic_summary": summary.reset_index(), "station_map_ml_only_counts": map_counts.reset_index(),
    }
    for name, table in summaries.items():
        table.to_csv(output / f"{name}.csv", index=False)
    scatter.to_csv(package / "graphical_abstract_source.csv", index=False)
    write_latex_table(summary, package / "model_family_diagnostic_summary.tex")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    plot_profiles(profiles, package)
    plot_skill_alpha(scatter, package)
    plot_thresholds(sensitivity, package)
    plot_exceedance(events, package)
    plot_murphy(decomposition, package)

    provenance = {
        "base_commit": BASE, "included_models": MODELS, "additional_reference": REFERENCE,
        "source_sha256_relative_to_evidence_paper_a": hashes,
        "derived_rows": {TABLES[kind]: len(table) for kind, table in filtered.items()},
        "dm_adjustment": "Post hoc BH by dataset across finite raw p-values from four retained models. "
                         "Original p, q, DM statistics and pair counts are retained.",
        "figure_sources_relative_to_derived_directory": FIGURE_SOURCES,
        "generator": "scripts/build_paper_a_four_models.py",
        "historical_intervals_exported": not args.omit_historical_intervals,
        "versions": {"pandas": pd.__version__, "matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "derived_csv_sha256": {name: sha256(output / name)
                               for name in sorted((*TABLES.values(), *(f"{key}.csv" for key in summaries)))},
    }
    (output / "derivation_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("PASS: source hashes, cell grids, copied values, original and revised BH, summary table, "
          "thresholds, exceedances and ML station-map counts")


if __name__ == "__main__":
    main()
