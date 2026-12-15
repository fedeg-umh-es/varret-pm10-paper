#!/usr/bin/env python3
"""Fetch official MITECO daily PM10 files (2017-2024) and rebuild the 17 station series.

Replaces the URL patterns of ``scripts/download_miteco_stations.py``, which
return MITECO's 404 page as of 2026-12-14. The URLs below were resolved from
the yearly "Datos oficiales" pages of MITECO on 2026-12-14.

Outputs
-------
- ``data/raw/stations/<PUNTO_MUESTREO>.csv`` (``date,pm10``; observed days only;
  git-ignored by ``data/raw/*``) for the 14 MITECO stations of Paper A.
- ``evidence/paper_a/phase0/raw_series_manifest.csv``: SHA-256 of every
  downloaded ZIP and of every station series, plus, when ``--predictions`` is
  given, an exact-match check against ``y_true`` of the row-level release.

The three stations already shipped in ``data/raw/`` (Elx, Valencia-Vivers,
Zarra) are hashed and checked but not re-downloaded.

Usage
-----
    python -I scripts/fetch_miteco_daily_pm10.py --download-dir <empty dir> \
        [--predictions predictions_all_stations.csv]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.miteco.gob.es"
DAILY_ZIP_URLS = {
    2017: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/diarios_tcm30-481444.zip",
    2018: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/dd_2018_tcm30-501405.zip",
    2019: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/diarios_2019_tcm30-513558.zip",
    2020: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/diarios_2020_tcm30-531263.zip",
    2021: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/datos_diarios_tcm30-545536.zip",
    2022: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/sgalsi/atm%C3%B3sfera-y-calidad-del-aire/evaluaci%C3%B3n-2022/Datos%20diarios%202022.zip",
    2023: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/sgalsi/atm%c3%b3sfera-y-calidad-del-aire/evaluaci%c3%b3n-2023/Datos%20diarios%202023.zip",
    2024: "/content/dam/miteco/es/calidad-y-evaluacion-ambiental/sgalsi/atm%c3%b3sfera-y-calidad-del-aire/evaluaci%c3%b3n-2024/Datos_DD_2024.zip",
}
MITECO_STATIONS = [
    "08019004_10_M", "08019028_10_M", "08019043_10_M", "08019045_10_M", "08019052_10_M",
    "08019054_10_M", "08263007_10_M", "22125001_10_M", "43004005_10_M", "43004006_10_M",
    "44013007_10_M", "44216001_10_M", "45153999_10_M", "50008001_10_M",
]
LOCAL_STATIONS = {
    "e1_rr_daily": ROOT / "data/raw/pm10_daily.csv",
    "e1_rr_valencia_vivers": ROOT / "data/raw/pm10_valencia_vivers.csv",
    "e1_rr_zarra_emep": ROOT / "data/raw/pm10_zarra_emep.csv",
}
STATIONS_DIR = ROOT / "data/raw/stations"
MANIFEST = ROOT / "evidence/paper_a/phase0/raw_series_manifest.csv"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(url: str, dest: Path) -> bytes:
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "research-reproduction-client"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            dest.write_bytes(resp.read())
    data = dest.read_bytes()
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise SystemExit(f"Not a ZIP archive: {url}")
    return data


def pm10_long(data: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(data))
    names = [n for n in z.namelist() if Path(n).name.upper().startswith("PM10_DD")]
    if len(names) != 1:
        raise SystemExit(f"Expected one PM10_DD file, found {names}")
    df = pd.read_csv(io.BytesIO(z.read(names[0])), sep=";", encoding="latin1", dtype=str)
    df.columns = df.columns.str.strip().str.upper()
    dcols = [c for c in df.columns if c.startswith("D") and c[1:].isdigit()]
    long = df.melt(id_vars=["PUNTO_MUESTREO", "ANNO", "MES"], value_vars=dcols, var_name="D", value_name="pm10")
    long["date"] = pd.to_datetime(
        dict(year=long.ANNO.astype(int), month=long.MES.astype(int), day=long.D.str[1:].astype(int)),
        errors="coerce",
    )
    long["pm10"] = pd.to_numeric(long["pm10"].str.replace(",", "."), errors="coerce")
    return long.dropna(subset=["date", "pm10"])[["PUNTO_MUESTREO", "date", "pm10"]]


def check(series: pd.DataFrame, rl: pd.DataFrame | None, dataset: str) -> dict:
    if rl is None:
        return {}
    g = rl[rl.dataset == dataset]
    m = g.merge(series, on="date", how="left")
    ok = m.pm10.notna()
    diff = (m.pm10[ok] - m.y_true[ok]).abs()
    return {
        "rowlevel_dates": int(len(g)),
        "rowlevel_dates_missing_in_series": int((~ok).sum()),
        "rowlevel_value_mismatches": int((diff > 1e-9).sum()),
        "rowlevel_max_abs_diff": float(diff.max()) if len(diff) else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--download-dir", type=Path, required=True, help="Directory for the raw ZIPs (outside the repo)")
    ap.add_argument("--predictions", type=Path, help="Row-level release asset for the exact-match check")
    args = ap.parse_args()
    args.download_dir.mkdir(parents=True, exist_ok=True)
    STATIONS_DIR.mkdir(parents=True, exist_ok=True)

    rl = None
    if args.predictions:
        rl = pd.read_csv(args.predictions, usecols=["dataset", "date", "y_true"], parse_dates=["date"])
        rl = rl.drop_duplicates(["dataset", "date"])

    rows, frames = [], []
    for year, path in DAILY_ZIP_URLS.items():
        data = fetch(BASE + path, args.download_dir / f"DD_{year}.zip")
        rows.append({"kind": "source_zip", "id": str(year), "path_or_url": BASE + path, "sha256": sha256_bytes(data), "n_obs": np.nan})
        frames.append(pm10_long(data))
    allpm = pd.concat(frames, ignore_index=True)

    for pid in MITECO_STATIONS:
        s = allpm[allpm.PUNTO_MUESTREO == pid][["date", "pm10"]]
        dups = int(s.date.duplicated().sum())
        s = s.drop_duplicates("date").sort_values("date")
        out = STATIONS_DIR / f"{pid}.csv"
        s.assign(date=s.date.dt.strftime("%Y-%m-%d")).to_csv(out, index=False)
        rows.append({
            "kind": "station_series_miteco", "id": pid, "path_or_url": str(out.relative_to(ROOT)),
            "sha256": sha256_bytes(out.read_bytes()), "n_obs": len(s), "duplicate_dates": dups,
            "first_date": s.date.min().date(), "last_date": s.date.max().date(),
            **check(s, rl, f"e1_rr_{pid}"),
        })
    for ds, path in LOCAL_STATIONS.items():
        s = pd.read_csv(path, parse_dates=["date"])[["date", "pm10"]].dropna()
        rows.append({
            "kind": "station_series_local", "id": ds, "path_or_url": str(path.relative_to(ROOT)),
            "sha256": sha256_bytes(path.read_bytes()), "n_obs": len(s), "duplicate_dates": int(s.date.duplicated().sum()),
            "first_date": s.date.min().date(), "last_date": s.date.max().date(),
            **check(s.drop_duplicates("date"), rl, ds),
        })

    man = pd.DataFrame(rows)
    man["retrieved"] = "2026-12-14"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(MANIFEST, index=False)
    print(man.drop(columns=["path_or_url"]).to_string(index=False))
    if rl is not None:
        st = man[man.kind != "source_zip"]
        bad = st[(st.rowlevel_dates_missing_in_series > 0) | (st.rowlevel_value_mismatches > 0)]
        print("\nEXACT MATCH WITH ROW-LEVEL: " + ("YES (17/17)" if bad.empty and len(st) == 17 else f"NO: {bad.id.tolist()}"))


if __name__ == "__main__":
    main()
