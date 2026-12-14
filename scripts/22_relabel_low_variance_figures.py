#!/usr/bin/env python3
"""Regenerate two Paper A figures with the manuscript's "low-variance" wording.

Only the visible labels change ("collapse" -> "low-variance"); data, layout and
plotting code are those of the existing builders:
- figure_threshold_sensitivity.pdf: ``plot_thresholds`` from
  ``scripts/build_paper_a_four_models.py`` on
  ``evidence/paper_a/four_model_revision/threshold_sensitivity.csv``.
- station_map_ml_only_collapse_rate.pdf: ``_ml_station_collapse_rates`` and
  ``_ml_map_with_cartopy`` from ``scripts/generate_figures_3_to_6.py`` on
  ``evidence/paper_a/four_model_revision/variance_retention_all_stations.csv``.
  The file name is kept so that the manuscript reference does not change.

Usage: python scripts/22_relabel_low_variance_figures.py --package submission_package/ems
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/paper_a/four_model_revision"


def threshold_figure(package: Path) -> None:
    builder = runpy.run_path(str(ROOT / "scripts/build_paper_a_four_models.py"))
    sensitivity = pd.read_csv(EVIDENCE / "threshold_sensitivity.csv", float_precision="round_trip")
    builder["plot_thresholds"](sensitivity, package)


def station_map(package: Path) -> None:
    maps = runpy.run_path(str(ROOT / "scripts/generate_figures_3_to_6.py"))
    df = pd.read_csv(EVIDENCE / "variance_retention_all_stations.csv")
    points = maps["_ml_station_collapse_rates"](df)
    fig = maps["_ml_map_with_cartopy"](points)
    ax = fig.axes[0]
    ax.set_title("PM10 station map: direct-model low-variance share", fontsize=10, fontweight="bold", pad=8)
    ax.get_legend().set_title("Low-variance share", prop={"size": 7})
    # As in the original figure, outline and label the stations below 14/14.
    import cartopy.crs as ccrs
    short = {"Barcelona Vall d'Hebron": "Vall d'Hebron"}
    for _, row in points[points["collapse_rate"] < 1].iterrows():
        ax.scatter(row["lon"], row["lat"], s=40 + 220 * row["collapse_rate"], facecolor="none",
                   edgecolor="black", linewidth=1.2, zorder=6, transform=ccrs.PlateCarree())
        ax.annotate(short.get(row["station_name"], row["station_name"]), (row["lon"], row["lat"]),
                    xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=(6, 6),
                    textcoords="offset points", fontsize=7, zorder=7,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "black",
                          "linewidth": 0.6})
    for ext in ("pdf", "png"):
        fig.savefig(package / f"station_map_ml_only_collapse_rate.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", type=Path, required=True)
    args = ap.parse_args()
    args.package.mkdir(parents=True, exist_ok=True)
    threshold_figure(args.package)
    station_map(args.package)


if __name__ == "__main__":
    main()
