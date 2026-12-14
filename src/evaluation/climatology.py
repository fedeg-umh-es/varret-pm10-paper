"""Leakage-safe climatological baselines for rolling-origin evaluation.

Two baselines, both computed only from observations dated on or before the
forecast origin (the same expanding training window used by
``scripts/01_generate_e1_rr_lags_only_predictions.py``):

- ``clim_mean`` (C1): mean of all observed values with date <= origin.
- ``clim_month`` (C2): mean of observed values with date <= origin whose
  calendar month equals the month of the *target* date. Falls back to NaN if
  that month has no history yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _observed(series: pd.DataFrame) -> pd.DataFrame:
    s = series[["date", "pm10"]].copy()
    s["date"] = pd.to_datetime(s["date"])
    s["pm10"] = pd.to_numeric(s["pm10"], errors="coerce")
    s = s.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return s


def climatology_at_origins(series: pd.DataFrame, origins: pd.Series, targets: pd.Series) -> pd.DataFrame:
    """Return C1 and C2 for each (origin, target) pair.

    Parameters
    ----------
    series
        DataFrame with ``date`` and ``pm10`` (observed values; NaN allowed).
    origins, targets
        Aligned Series of forecast-origin and target dates.
    """
    s = _observed(series)
    origins = pd.to_datetime(pd.Series(origins)).reset_index(drop=True)
    targets = pd.to_datetime(pd.Series(targets)).reset_index(drop=True)

    dates = s["date"].to_numpy()
    csum = np.cumsum(s["pm10"].to_numpy(float))
    # number of observations with date <= origin
    k = np.searchsorted(dates, origins.to_numpy(), side="right")
    clim_mean = np.where(k > 0, csum[np.maximum(k - 1, 0)] / np.maximum(k, 1), np.nan)

    clim_month = np.full(len(origins), np.nan)
    tmonth = targets.dt.month.to_numpy()
    for month in range(1, 13):
        sm = s[s["date"].dt.month == month]
        sel = tmonth == month
        if sm.empty or not sel.any():
            continue
        mdates = sm["date"].to_numpy()
        mcsum = np.cumsum(sm["pm10"].to_numpy(float))
        km = np.searchsorted(mdates, origins.to_numpy()[sel], side="right")
        clim_month[sel] = np.where(km > 0, mcsum[np.maximum(km - 1, 0)] / np.maximum(km, 1), np.nan)

    return pd.DataFrame({"clim_mean": clim_mean, "clim_month": clim_month, "n_hist": k})
