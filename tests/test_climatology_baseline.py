"""Leakage and correctness tests for the climatological baselines."""

import numpy as np
import pandas as pd

from src.evaluation.climatology import climatology_at_origins


def _series() -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", "2018-12-31", freq="D")
    rng = np.random.default_rng(0)
    vals = rng.normal(20, 5, len(dates))
    vals[::11] = np.nan  # gaps must be ignored, not imputed
    return pd.DataFrame({"date": dates, "pm10": vals})


def test_clim_mean_uses_only_history_up_to_origin() -> None:
    s = _series()
    origin = pd.Timestamp("2017-06-15")
    out = climatology_at_origins(s, pd.Series([origin]), pd.Series([origin + pd.Timedelta(days=3)]))
    expected = s.loc[s.date <= origin, "pm10"].mean()
    assert np.isclose(out.clim_mean.iloc[0], expected)


def test_future_values_do_not_change_baseline() -> None:
    s = _series()
    origin = pd.Timestamp("2018-03-01")
    target = origin + pd.Timedelta(days=7)
    base = climatology_at_origins(s, pd.Series([origin]), pd.Series([target]))
    s2 = s.copy()
    s2.loc[s2.date > origin, "pm10"] = 1e6  # poison the future
    poisoned = climatology_at_origins(s2, pd.Series([origin]), pd.Series([target]))
    assert np.allclose(base.to_numpy(), poisoned.to_numpy(), equal_nan=True)


def test_clim_month_uses_target_month_history() -> None:
    s = _series()
    origin = pd.Timestamp("2018-01-29")
    target = pd.Timestamp("2018-02-03")  # month differs from origin month
    out = climatology_at_origins(s, pd.Series([origin]), pd.Series([target]))
    hist = s[(s.date <= origin) & (s.date.dt.month == 2)]
    assert np.isclose(out.clim_month.iloc[0], hist.pm10.mean())


def test_no_history_gives_nan() -> None:
    s = _series()
    origin = pd.Timestamp("2016-12-31")
    out = climatology_at_origins(s, pd.Series([origin]), pd.Series([origin + pd.Timedelta(days=1)]))
    assert np.isnan(out.clim_mean.iloc[0]) and np.isnan(out.clim_month.iloc[0])
