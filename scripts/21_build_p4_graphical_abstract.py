#!/usr/bin/env python3
"""Draw the EMS graphical abstract from the frozen Phase 1 climatology table."""
import argparse
from pathlib import Path

import numpy as np
from build_paper_a_four_models import COLORS, NAMES, export_figure, plt, read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=Path("outputs/p4_phase1"))
    parser.add_argument("--output", type=Path, default=Path("submission_package/ems"))
    args = parser.parse_args()
    models = ["hgb_direct", "ridge_direct", "sarima"]
    table = read_table(args.phase1 / "tables/climatology_support.csv")
    cases = table.loc[table.model.isin(models) & table.horizon.between(4, 7)]
    data = cases.groupby("model").agg(
        cells=("horizon", "size"),
        skill_vs_persistence=("skill_pers_sub", "median"),
        skill_vs_climatology=("skill_vs_clim_roll365", "median"),
        trailing_mean_vs_persistence=("skill_clim_roll365_vs_pers", "median"),
        alpha=("alpha_model_sub", "median"),
    ).loc[models]
    if not data.cells.eq(68).all():
        raise ValueError("Expected 68 paired cells per model at days 4–7")
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output / "graphical_abstract_source.csv")

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.65), layout="constrained")
    y = np.arange(len(models))
    for ax, columns, title in (
        (left, ["skill_vs_persistence", "skill_vs_climatology"], "Changing the RMSE reference"),
        (right, ["alpha"], "Forecast variance relative to observed"),
    ):
        for index, column in enumerate(columns):
            offset = 0 if len(columns) == 1 else (-0.14, 0.14)[index]
            colors = [COLORS[model] for model in models] if len(columns) == 1 else ("#286e96", "#85515d")[index]
            ax.barh(y + offset, data[column], height=0.25, color=colors,
                    label={"skill_vs_persistence": "vs persistence",
                           "skill_vs_climatology": "vs trailing mean", "alpha": "Variance ratio"}[column])
        ax.set(title=title, yticks=y, yticklabels=[NAMES[model] for model in models])
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    left.axvline(0, color="#555555", linewidth=1)
    left.set_xlabel("Median RMSE skill")
    left.legend(loc="center right", bbox_to_anchor=(1, 0.68), frameon=False, fontsize=9)
    right.axvline(0.5, linestyle="--", color="#777777", linewidth=1)
    right.set(xlim=(0, 0.54), xlabel=r"Median variance ratio $\alpha$")
    fig.suptitle(r"Daily PM$_{10}$ forecasts at lead times of 4–7 days",
                 fontsize=15, fontweight="bold")
    fig.supxlabel("68 station–horizon cells per model, evaluated on dates paired with each reference", fontsize=9)
    for extension in ("pdf", "png"):
        path = args.output / f"graphical_abstract.{extension}"
        if extension == "png":
            fig.savefig(path, dpi=300)
        else:
            export_figure(fig, path)
    plt.close(fig)


if __name__ == "__main__":
    main()
