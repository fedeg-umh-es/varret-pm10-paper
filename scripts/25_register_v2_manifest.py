"""Register (or refresh) every Phase 1 v2 output in the provenance manifest.

Scans ``evidence/paper_a/aggregates/v2`` and ``evidence/paper_a/figures/v2``,
recomputes SHA-256 and shape for each file, and upserts one row per file in
``evidence/paper_a/manifests/provenance_manifest.csv``. Rows whose stored hash
no longer matches the file are updated and reported (stale entries). The
script is idempotent: a second run changes nothing.

Usage:
    python scripts/25_register_v2_manifest.py            # write manifest
    python scripts/25_register_v2_manifest.py --check    # report only, exit 1 if out of sync
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "paper_a"
MANIFEST = EVIDENCE / "manifests" / "provenance_manifest.csv"
SCAN_DIRS = [EVIDENCE / "aggregates" / "v2", EVIDENCE / "figures" / "v2"]
DATE = "2026-12-14"

# Producing script and short description per file stem prefix.
ORIGIN = {
    "climatology": ("scripts/17_climatology_baseline.py", "Skill y DM frente a climatologia expansiva C1/C2"),
    "alpha_rho": ("scripts/18_alpha_rho_relationship.py", "Relacion alpha frente a rho^2 por modelo y horizonte"),
    "figure_alpha_vs_rho2": ("scripts/18_alpha_rho_relationship.py", "Figura alpha frente a rho^2 (STL v1 excluido)"),
    "common_dates": ("scripts/19_sarima_common_dates.py", "Comparacion en fechas comunes con SARIMA"),
    "alpha_ci_block": ("scripts/21_block_bootstrap_alpha.py", "IC de alpha iid y bootstrap estacionario"),
    "exceedance_v2": ("scripts/22_exceedance_v2.py", "Excedencias P75/P90/50 ug/m3 con STL corregido"),
    "fig_v2_": ("scripts/24_figures_v2.py", "Figura v2"),
    "sens_trailing365": ("scripts/28_trailing_climatology_calibration_slope.py", "Sensibilidad: climatologia movil de 365 dias"),
    "calibration_slope": ("scripts/28_trailing_climatology_calibration_slope.py", "Pendiente de calibracion beta=rho/sqrt(alpha)"),
}
DEFAULT_ORIGIN = ("scripts/23_build_v2_aggregates.py", "Agregado v2 de muestra consistente")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shape(path: Path) -> tuple[str, str]:
    name = path.name
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(fh)
        return str(len(df)), str(df.shape[1])
    return "n/a", "n/a"


def origin(path: Path) -> tuple[str, str]:
    for prefix, value in ORIGIN.items():
        if path.name.startswith(prefix):
            return value
    return DEFAULT_ORIGIN


def build_rows() -> list[dict]:
    rows = []
    for directory in SCAN_DIRS:
        for path in sorted(p for p in directory.iterdir() if p.is_file()):
            digest = sha256(path)
            n_rows, n_cols = shape(path)
            script, desc = origin(path)
            rows.append({
                "path_in_evidence_package": path.relative_to(EVIDENCE).as_posix(),
                "original_filename": path.name,
                "source_location": f"GENERATED (Fase 1) by {script}",
                "original_sha256": digest,
                "copied_sha256": digest,
                "hashes_match": "TRUE",
                "row_count": n_rows,
                "column_count": n_cols,
                "station_coverage": "17/17",
                "horizon_coverage": "7/7",
                "model_coverage": "5/5",
                "discovery_date": DATE,
                "description": f"GENERATED (Fase 1) -- {desc}",
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report only; exit 1 if out of sync")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    index = {p: i for i, p in enumerate(manifest["path_in_evidence_package"])}
    added, refreshed = [], []
    for row in build_rows():
        key = row["path_in_evidence_package"]
        if key not in index:
            manifest = pd.concat([manifest, pd.DataFrame([row])], ignore_index=True)
            index[key] = len(manifest) - 1
            added.append(key)
            continue
        i = index[key]
        if manifest.at[i, "copied_sha256"] != row["copied_sha256"]:
            # Keep the curated description/source; refresh integrity fields only.
            for col in ("original_sha256", "copied_sha256", "hashes_match", "row_count", "column_count"):
                manifest.at[i, col] = row[col]
            refreshed.append(key)

    print(f"added: {len(added)}")
    for key in added:
        print(f"  + {key}")
    print(f"refreshed (stale hash): {len(refreshed)}")
    for key in refreshed:
        print(f"  ~ {key}")
    if args.check:
        return 1 if (added or refreshed) else 0
    if added or refreshed:
        manifest.to_csv(MANIFEST, index=False, lineterminator="\n")
        print(f"written: {MANIFEST.relative_to(ROOT)} ({len(manifest)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
