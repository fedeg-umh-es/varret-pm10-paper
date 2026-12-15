#!/usr/bin/env python3
"""Phase 1.2: relation between variance retention alpha and rho^2.

Identity (exact, per cell): alpha = (rho + delta)^2 with
delta = (sigma_f - rho * sigma_o) / sigma_o, the signed, normalised conditional
bias term of the Murphy (1988) MSE decomposition. For a conditionally unbiased
forecast (delta = 0), alpha = rho^2.

Inputs : phase0 per-cell table (evidence/paper_a/phase0/phase0_cells.csv),
         itself derived from the v1 row-level release.
Outputs: evidence/paper_a/aggregates/v2/alpha_rho_by_model_horizon.csv
         evidence/paper_a/aggregates/v2/alpha_rho_summary.json
         evidence/paper_a/figures/v2/figure_alpha_vs_rho2.{pdf,png}

stl_ridge_direct (v1) carries the level double-counting defect; it is kept in
the table and excluded from the figure until task 1.4 supersedes it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "evidence/paper_a/phase0/phase0_cells.csv"
OUT_TAB = ROOT / "evidence/paper_a/aggregates/v2"
OUT_FIG = ROOT / "evidence/paper_a/figures/v2"
FIG_MODELS = [
    ("hgb_direct", "HGB direct"),
    ("ridge_direct", "Ridge direct"),
    ("sarima", "SARIMA"),
    ("persistence", "Persistence"),
    ("seasonal_naive", "Seasonal naive"),
]
INK, INK2, GRID, MARK = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0"


def main() -> None:
    c = pd.read_csv(CELLS)
    c["alpha_over_rho2"] = c["alpha"] / c["rho2"]
    c["identity_err"] = ((c["rho"] + c["delta"]) ** 2 - c["alpha"]).abs()
    if c["identity_err"].max() > 1e-10:
        raise SystemExit("Identity alpha = (rho + delta)^2 violated")

    tab = c.groupby(["model", "horizon"]).agg(
        cells=("alpha", "size"),
        median_rho=("rho", "median"),
        median_rho2=("rho2", "median"),
        median_alpha=("alpha", "median"),
        median_delta=("delta", "median"),
        median_alpha_over_rho2=("alpha_over_rho2", "median"),
        median_share_cond_bias=("share_cond_bias", "median"),
    ).reset_index().round(4)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_TAB / "alpha_rho_by_model_horizon.csv", index=False)

    summ = {}
    for m, g in c.groupby("model"):
        summ[m] = {
            "corr_alpha_rho2": round(float(np.corrcoef(g.alpha, g.rho2)[0, 1]), 4),
            "median_abs_alpha_minus_rho2": round(float((g.alpha - g.rho2).abs().median()), 4),
            "median_delta": round(float(g.delta.median()), 4),
            "share_cells_delta_gt_0": round(float((g.delta > 0).mean()), 4),
        }
    summ["_identity_max_abs_err"] = float(c["identity_err"].max())
    (OUT_TAB / "alpha_rho_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, len(FIG_MODELS), figsize=(11.5, 2.9), sharex=True, sharey=True)
    lim = (5e-4, 3.0)
    ref = np.logspace(np.log10(lim[0]), np.log10(lim[1]), 50)
    for ax, (m, label) in zip(axes, FIG_MODELS):
        g = c[c.model == m]
        ax.plot(ref, ref, color=INK2, lw=1, ls="--", zorder=1)
        ax.scatter(g.rho2, g.alpha, s=14, color=MARK, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        r = summ[m]["corr_alpha_rho2"]
        ax.set_title(f"{label}\nr(α, ρ²) = {r:.2f}", fontsize=9, color=INK)
        ax.set_xlabel("ρ² (squared correlation)")
    axes[0].set_ylabel("α (variance retention)")
    axes[0].text(1.2e-3, 1.6, "α = ρ²", color=INK2, fontsize=8, rotation=0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"figure_alpha_vs_rho2.{ext}", dpi=200, metadata={"CreationDate": None} if ext == "pdf" else None)
    print(tab[tab.model.isin(["hgb_direct", "ridge_direct", "sarima"])].to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
