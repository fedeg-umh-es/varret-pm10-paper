"""Tests for the stationary bootstrap of alpha."""

import numpy as np

from src.diagnostics.bootstrap import (
    alpha_ci_stationary,
    default_block_length,
    stationary_bootstrap_indices,
)


def test_indices_in_range_and_shape() -> None:
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(50, 20, 5.0, rng)
    assert idx.shape == (20, 50)
    assert idx.min() >= 0 and idx.max() < 50


def test_mean_block_length_close_to_parameter() -> None:
    rng = np.random.default_rng(1)
    idx = stationary_bootstrap_indices(2000, 50, 10.0, rng)
    breaks = (np.diff(idx, axis=1) % 2000) != 1
    mean_len = idx.shape[1] / (1 + breaks.sum(axis=1).mean())
    assert 8.0 < mean_len < 12.0


def test_block_length_one_is_near_iid_and_ci_contains_point() -> None:
    rng = np.random.default_rng(2)
    y = rng.normal(size=500)
    f = 0.5 * y + rng.normal(scale=0.3, size=500)
    lo, hi = alpha_ci_stationary(y, f, block_length=1.0, n_boot=500, seed=3)
    point = f.var() / y.var()
    assert lo < point < hi


def test_wider_ci_under_dependence() -> None:
    rng = np.random.default_rng(4)
    n = 1500
    e = np.zeros(n)
    f = np.zeros(n)
    for t in range(1, n):  # two independent AR(1) processes
        e[t] = 0.9 * e[t - 1] + rng.normal()
        f[t] = 0.9 * f[t - 1] + rng.normal(scale=0.4)
    lo1, hi1 = alpha_ci_stationary(e, f, block_length=1.0, n_boot=400, seed=5)
    lo2, hi2 = alpha_ci_stationary(e, f, block_length=30.0, n_boot=400, seed=5)
    assert (hi2 - lo2) > (hi1 - lo1)


def test_default_block_length() -> None:
    assert default_block_length(1469, 1) == 11
    assert default_block_length(106, 7) == 7
