#!/usr/bin/env python3
"""Phase 1.6: v2 review figures from the v2 aggregate tables.

Draft figures for author review of Phase 1 results (final styling in Phase 2).
All inputs are versioned tables in evidence/paper_a/aggregates/v2/.

  fig_v2_horizon_profiles   : median skill vs persistence, vs climatology (C1),
                              and alpha, by horizon and model
  fig_v2_alpha_vs_rho2      : alpha vs rho^2 per model (corrected STL included)
  fig_v2_threshold_sensitivity : collapse rate vs alpha threshold
  fig_v2_exceedance_recall  : mean recall by horizon (abs_50, P75/P90 training history)
  fig_v2_murphy_shares      : median share of MSE components by model
  fig_v2_skill_alpha_space  : model medians of skill vs alpha with IQR bars

Palette: categorical slots 1-5 of the dataviz reference palette (validated,
light mode; contrast WARN -> markers + legend as secondary encoding).
Persistence/climatology references in neutral grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "evidence/paper_a/aggregates/v2"
OUT = ROOT / "evidence/paper_a/figures/v2"
MODELS = [
    ("hgb_direct", "HGB direct", "#257de0", "o"),
    ("ridge_direct", "Ridge direct", "#f47230", "s"),
    ("sarima", "SARIMA (common dates)", "#00b894", "^"),
    ("seasonal_naive", "Seasonal naive", "#f2a600", "D"),
    ("stl_ridge_direct", "STL+Ridge (corrected)", "#ee7fac", "v"),
]
INK, INK2, GRID, REF = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#8a8a8a"


def _style() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})


def _grid(ax) -> None:
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def horizon_profiles(master: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    panels = [("skill", "Skill vs persistence (RMSE)"), ("skill_clim_mean", "Skill vs climatology C1 (RMSE)"), ("alpha", "Variance retention α")]
    for ax, (col, title) in zip(axes, panels):
        for m, label, color, mk in MODELS:
            med = master[master.model == m].groupby("horizon")[col].median()
            ax.plot(med.index, med.values, color=color, marker=mk, ms=4.5, lw=2, label=label)
        ax.axhline(0 if col != "alpha" else 1, color=REF, lw=1, ls="--")
        if col == "alpha":
            ax.axhline(0.5, color=REF, lw=0.8, ls=":")
            ax.text(7.05, 0.5, "0.5", color=INK2, fontsize=7, va="center")
        if col == "skill":
            ax.set_ylim(-0.6, 0.35)
            ax.text(1, 0.02, "persistence", color=INK2, fontsize=7)
        if col == "skill_clim_mean":
            ax.set_ylim(-0.45, 0.25)
            ax.text(1, 0.012, "climatology", color=INK2, fontsize=7)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Horizon h (days)")
        ax.set_xticks(range(1, 8))
        _grid(ax)
    axes[0].set_ylabel("Median over 17 stations")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "fig_v2_horizon_profiles")


def alpha_rho(master: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.9), sharex=True, sharey=True)
    lim = (5e-4, 3.0)
    ref = np.logspace(np.log10(lim[0]), np.log10(lim[1]), 50)
    for ax, (m, label, color, mk) in zip(axes, MODELS):
        g = master[master.model == m]
        r = np.corrcoef(g.alpha, g.rho**2)[0, 1]
        ax.plot(ref, ref, color=REF, lw=1, ls="--")
        ax.scatter(g.rho**2, g.alpha, s=14, color=color, marker=mk, alpha=0.8, edgecolor="white", linewidth=0.4)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"{label}\nr(α, ρ²) = {r:.2f}", fontsize=8.5, color=INK)
        ax.set_xlabel("ρ²")
        _grid(ax)
    axes[0].set_ylabel("α")
    axes[0].text(1.2e-3, 1.4, "α = ρ²", color=INK2, fontsize=7.5)
    fig.tight_layout()
    _save(fig, "fig_v2_alpha_vs_rho2")


def threshold_sensitivity(sens: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m, label, color, mk in MODELS:
        g = sens[sens.group == m].sort_values("threshold")
        ax.plot(g.threshold, g.collapse_rate_pct, color=color, marker=mk, ms=4.5, lw=2, label=label)
    ax.axvline(0.5, color=REF, ls="--", lw=1)
    ax.set_xlabel("α threshold for 'collapse'")
    ax.set_ylabel("Collapsed cells (%)")
    ax.set_ylim(-3, 103)
    _grid(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    _save(fig, "fig_v2_threshold_sensitivity")


def exceedance(exc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for ax, (tt, title) in zip(axes, [("p75_train", "P75 (training history)"), ("p90_train", "P90 (training history)"), ("abs_50", "50 µg/m³ limit value")]):
        sub = exc[exc.threshold_type == tt]
        p = sub[sub.model == "persistence"].groupby("horizon").recall.mean()
        ax.plot(p.index, p.values, color=REF, lw=1.6, ls="--", label="Persistence")
        for m, label, color, mk in MODELS:
            r = sub[sub.model == m].groupby("horizon").recall.mean()
            ax.plot(r.index, r.values, color=color, marker=mk, ms=4.5, lw=2, label=label)
        base = sub[sub.model == "persistence"].base_rate.mean()
        ax.set_title(f"{title}\nmean base rate {base:.1%}", fontsize=9, color=INK)
        ax.set_xlabel("Horizon h (days)")
        ax.set_xticks(range(1, 8))
        ax.set_ylim(0, 0.6)
        _grid(ax)
    axes[0].set_ylabel("Mean recall over stations")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig_v2_exceedance_recall")


def murphy(master: pd.DataFrame) -> None:
    comps = [("bias_sq", "Unconditional bias", "#257de0"), ("cond_bias_sq", "Conditional bias", "#f47230"),
             ("residual_sq", "Residual (1 − ρ²)σ²", "#b8b8b8")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = [lab for _, lab, _, _ in MODELS]
    x = np.arange(len(MODELS))
    bottom = np.zeros(len(MODELS))
    for col, lab, color in comps:
        vals = np.array([(master[master.model == m][col] / master[master.model == m].mse).median() for m, *_ in MODELS])
        ax.bar(x, vals, bottom=bottom, color=color, width=0.6, edgecolor="white", linewidth=1.5, label=lab)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([lab.replace(" (", "\n(") for lab in labels], fontsize=7.5)
    ax.set_ylabel("Median share of MSE")
    ax.set_ylim(0, 1.05)
    _grid(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.tight_layout()
    _save(fig, "fig_v2_murphy_shares")


def skill_alpha_space(master: pd.DataFrame) -> None:
    """Model-level median skill vs persistence against median alpha (IQR bars)."""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.axvspan(0, 0.5, color="#f2f2f2", zorder=0)
    ax.text(0.02, 0.97, "collapsed (α < 0.5)", transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
    ax.axhline(0, color=REF, ls="--", lw=1)
    ax.axvline(1, color=REF, ls=":", lw=1)
    ax.text(1.01, -0.33, "α = 1", fontsize=7.5, color=INK2)
    ax.text(0.52, 0.008, "persistence", fontsize=7.5, color=INK2)
    for m, label, color, marker in MODELS:
        d = master[master.model == m]
        xs, ys = d.alpha, d.skill
        x, y = xs.median(), ys.median()
        ax.errorbar(x, y, xerr=[[x - xs.quantile(.25)], [xs.quantile(.75) - x]],
                    yerr=[[y - ys.quantile(.25)], [ys.quantile(.75) - y]],
                    fmt=marker, color=color, ms=8, mec="white", mew=1, elinewidth=1.4, capsize=3, label=label, zorder=3)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(-0.35, 0.32)
    ax.set_xlabel("Variance retention α = Var(ŷ)/Var(y)")
    ax.set_ylabel("RMSE skill vs persistence")
    _grid(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    _save(fig, "fig_v2_skill_alpha_space")


def main() -> None:
    _style()
    master = pd.read_csv(AGG / "master_diagnostic_table_v2.csv")
    horizon_profiles(master)
    alpha_rho(master)
    threshold_sensitivity(pd.read_csv(AGG / "alpha_threshold_sensitivity_v2.csv"))
    exceedance(pd.read_csv(AGG / "exceedance_master_sample_v2.csv"))
    murphy(master)
    skill_alpha_space(master)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
