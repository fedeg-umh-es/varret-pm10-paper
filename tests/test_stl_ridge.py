"""Regression tests for the STL+Ridge level double-counting defect (task 1.4)."""

import numpy as np
import pandas as pd
import pytest

from src.models.stl_ridge import STLRidgeForecaster


def _weekly_series(level: float = 40.0, n_days: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="D")
    weekly = 4.0 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    ar = np.zeros(n_days)
    for t in range(1, n_days):
        ar[t] = 0.6 * ar[t - 1] + rng.normal(0, 3)
    return pd.DataFrame({"date": dates, "pm10": level + weekly + ar})


def _rolling_bias(addback: str) -> float:
    df = _weekly_series()
    errs = []
    for k in range(700, 880, 10):
        train, target = df.iloc[: k + 1], df.iloc[k + 3]
        m = STLRidgeForecaster(seasonal_addback=addback).fit(train)
        errs.append(m.predict_horizon(3) - target.pm10)
    return float(np.mean(errs))


def test_component_addback_is_approximately_unbiased() -> None:
    assert abs(_rolling_bias("component")) < 3.0


def test_raw_addback_reproduces_level_double_counting() -> None:
    # v1 behaviour: bias close to the series level (40)
    assert _rolling_bias("raw") == pytest.approx(40.0, abs=5.0)


def test_invalid_addback_rejected() -> None:
    with pytest.raises(ValueError):
        STLRidgeForecaster(seasonal_addback="mean")
