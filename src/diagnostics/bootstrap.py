"""Stationary (Politis-Romano, 1994) bootstrap for the variance-retention ratio.

Pairs (y_true, y_pred) are resampled jointly, in blocks of geometric random
length with mean ``block_length``, wrapping circularly, which preserves the
serial dependence of consecutive forecast origins. The i.i.d. bootstrap used
in v1 (src/diagnostics/variance.py) ignores that dependence.
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(n: int, n_boot: int, block_length: float, rng: np.random.Generator) -> np.ndarray:
    """Return an (n_boot, n) array of stationary-bootstrap indices."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if block_length < 1:
        raise ValueError("block_length must be >= 1")
    p = 1.0 / block_length
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_boot)
    new_block = rng.random((n_boot, n)) < p
    starts = rng.integers(0, n, size=(n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def alpha_ci_stationary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_length: float,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI for alpha = Var(y_pred)/Var(y_true) (ddof=0)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(y_true), n_boot, block_length, rng)
    vt = y_true[idx].var(axis=1)
    vp = y_pred[idx].var(axis=1)
    alphas = np.where(vt > 0, vp / np.where(vt > 0, vt, 1.0), 0.0)
    lo, hi = np.percentile(alphas, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def default_block_length(n: int, horizon: int) -> int:
    """Rule used in Paper A: max(h, round(n^(1/3)))."""
    return int(max(horizon, round(n ** (1.0 / 3.0))))
