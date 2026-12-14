#!/usr/bin/env python3
"""Relation between variance retention and correlation (task 1.2).

Identity (exact, from the Murphy decomposition):
    alpha = sigma_f^2 / sigma_o^2 = (rho + delta)^2,
    delta = (sigma_f - rho * sigma_o) / sigma_o = sqrt(alpha) - rho,
where delta^2 * sigma_o^2 is the conditional-bias term of the Murphy
decomposition. A conditionally unbiased forecast (delta = 0; regression slope of
y on y_hat, beta = rho / sqrt(alpha), equal to 1) has alpha = rho^2.

Input: evidence/paper_a/aggregates/murphy_decomposition_all_stations.csv
(595 model cells + 119 persistence cells). Output: audit/p4_alpha_rho/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "evidence/paper_a/aggregates/murphy_decomposition_all_stations.csv"
ORDER = ["hgb_direct", "ridge_direct", "sarima", "seasonal_naive", "stl_ridge_direct", "persistence"]
LABEL = {"hgb_direct": "HGB direct", "ridge_direct": "Ridge direct", "sarima": "SARIMA",
         "seasonal_naive": "Seasonal naive", "stl_ridge_direct": "STL+Ridge",
         "persistence": "Persistence"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "audit/p4_alpha_rho")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(args.input)
    m["rho2"] = m.rho**2
    m["delta"] = np.sqrt(m.alpha) - m.rho
    m["beta_reliability"] = m.rho / np.sqrt(m.alpha)
    m["cond_bias_share_mse"] = m.cond_bias_sq / m.mse

    # Consistency checks against the stored Murphy terms.
    chk = pd.DataFrame({
        "check": ["alpha == (std_pred/std_true)^2", "cond_bias_sq == delta^2 * std_true^2",
                  "mse == bias_sq + cond_bias_sq + irreducible_sq",
                  "irreducible_sq == std_true^2 * (1 - rho^2)"],
        "max_abs_error": [
            float((m.alpha - (m.std_pred_ug / m.std_true_ug) ** 2).abs().max()),
            float((m.cond_bias_sq - m.delta**2 * m.std_true_ug**2).abs().max()),
            float((m.mse - m.bias_sq - m.cond_bias_sq - m.irreducible_sq).abs().max()),
            float((m.irreducible_sq - m.std_true_ug**2 * (1 - m.rho2)).abs().max()),
        ],
    })

    def summ(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_cells": len(g),
            "median_alpha": g.alpha.median(),
            "median_rho2": g.rho2.median(),
            "median_delta": g.delta.median(),
            "median_beta_reliability": g.beta_reliability.median(),
            "median_cond_bias_share_mse": g.cond_bias_share_mse.median(),
            "cells_abs_delta_lt_0.1": int((g.delta.abs() < 0.1).sum()),
            "corr_alpha_rho2": float(np.corrcoef(g.alpha, g.rho2)[0, 1]) if len(g) > 2 else np.nan,
            "cells_alpha_lt_0.5": int((g.alpha < 0.5).sum()),
            "cells_rho_lt_0.707": int((g.rho < np.sqrt(0.5)).sum()),
        })

    by_model = m.groupby("model").apply(summ, include_groups=False).reindex(ORDER).reset_index()
    by_mh = m.groupby(["model", "horizon"]).apply(summ, include_groups=False).reset_index()
    by_mh["model"] = pd.Categorical(by_mh.model, ORDER)
    by_mh = by_mh.sort_values(["model", "horizon"])

    m.to_csv(args.out_dir / "alpha_rho_cell_table.csv", index=False)
    by_model.to_csv(args.out_dir / "summary_by_model.csv", index=False)
    by_mh.to_csv(args.out_dir / "summary_by_model_horizon.csv", index=False)
    chk.to_csv(args.out_dir / "identity_checks.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), sharex=True)
    cmap = plt.get_cmap("viridis", 7)
    grid = np.linspace(0, 1, 50)
    for ax, model in zip(axes.flat, ORDER):
        g = m[m.model == model]
        sc = ax.scatter(g.rho2, g.alpha, c=g.horizon, cmap=cmap, vmin=0.5, vmax=7.5, s=14,
                        edgecolor="none", alpha=0.85)
        ax.plot(grid, grid, color="black", lw=0.9, label=r"$\alpha=\rho^2$")
        ax.axhline(0.5, color="grey", lw=0.7, ls="--")
        ax.set_title(LABEL[model], fontsize=10)
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, max(1.1, float(g.alpha.max()) * 1.05))
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes[1]:
        ax.set_xlabel(r"$\rho^2$ (forecast–observation)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"variance retention $\alpha$")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    cb = fig.colorbar(sc, ax=axes, ticks=range(1, 8), fraction=0.025, pad=0.02)
    cb.set_label("horizon h (days)")
    fig.savefig(args.out_dir / "figure_alpha_vs_rho2.pdf", bbox_inches="tight")
    fig.savefig(args.out_dir / "figure_alpha_vs_rho2.png", dpi=200, bbox_inches="tight")

    pd.set_option("display.width", 200)
    print(chk.to_string(index=False))
    print(by_model.round(3).to_string(index=False))
    print(by_mh[by_mh.model.isin(["hgb_direct", "ridge_direct", "sarima"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
