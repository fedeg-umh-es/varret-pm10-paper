"""Locate and load the 17 Paper A daily PM10 series.

Mapping between row-level ``dataset`` identifiers and raw series files:

- 14 MITECO stations: ``data/raw/stations/<PUNTO_MUESTREO>.csv``, rebuilt by
  ``scripts/fetch_miteco_daily_pm10.py`` (hashes in
  ``evidence/paper_a/phase0/raw_series_manifest.csv``).
- 3 stations shipped in ``data/raw/``.

``load_daily`` reproduces ``_load_daily_pm10`` of
``scripts/01_generate_e1_rr_lags_only_predictions.py``: complete daily calendar
between the first and last date, missing days as NaN, no imputation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOCAL = {
    "e1_rr_daily": ROOT / "data/raw/pm10_daily.csv",
    "e1_rr_valencia_vivers": ROOT / "data/raw/pm10_valencia_vivers.csv",
    "e1_rr_zarra_emep": ROOT / "data/raw/pm10_zarra_emep.csv",
}
MITECO_IDS = [
    "08019004_10_M", "08019028_10_M", "08019043_10_M", "08019045_10_M", "08019052_10_M",
    "08019054_10_M", "08263007_10_M", "22125001_10_M", "43004005_10_M", "43004006_10_M",
    "44013007_10_M", "44216001_10_M", "45153999_10_M", "50008001_10_M",
]
DATASETS = sorted([f"e1_rr_{i}" for i in MITECO_IDS] + list(LOCAL))


def series_path(dataset: str) -> Path:
    if dataset in LOCAL:
        return LOCAL[dataset]
    pid = dataset.removeprefix("e1_rr_")
    if pid not in MITECO_IDS:
        raise KeyError(f"Unknown Paper A dataset: {dataset}")
    return ROOT / "data/raw/stations" / f"{pid}.csv"


def load_daily(dataset: str) -> pd.DataFrame:
    path = series_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/fetch_miteco_daily_pm10.py")
    raw = pd.read_csv(path)
    df = raw[["date", "pm10"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    daily = df.set_index("date").reindex(full).rename_axis("date").reset_index()
    daily["pm10"] = pd.to_numeric(daily["pm10"], errors="coerce")
    return daily
