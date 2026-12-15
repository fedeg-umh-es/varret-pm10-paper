#!/usr/bin/env bash
# Phase 3.2: compile the EMS manuscript and the standalone supplement from
# submission_package/ems/ in a temporary directory and copy the PDFs back.
# Fails if LaTeX reports an error, an undefined reference/citation, or a BibTeX warning.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$ROOT/submission_package/ems"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
cp -r "$PKG/." "$BUILD/"
cd "$BUILD"

run() { pdflatex -interaction=nonstopmode -halt-on-error "$1" > /dev/null; }
check() {
  if grep -qiE "undefined (reference|citation)|There were undefined" "$1.log"; then
    echo "ERROR: undefined references in $1"; grep -iE "undefined" "$1.log" | head; exit 1
  fi
}

run paper_a_ems.tex; bibtex paper_a_ems > /dev/null
if grep -q "Warning--" paper_a_ems.blg; then echo "ERROR: BibTeX warnings"; grep "Warning--" paper_a_ems.blg; exit 1; fi
run paper_a_ems.tex; run paper_a_ems.tex; check paper_a_ems

cat > supplementary_standalone.tex <<'TEX'
\documentclass[3p,times,single-column]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\renewcommand{\ttdefault}{lmtt}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{hyperref}
\begin{document}
\begin{center}
{\Large Supplementary Material}\\[4pt]
{\large Variance Retention: A Forecast-Verification Diagnostic for Skilful-but-Smoothed Point Forecasts of Daily PM$_{10}$}\\[4pt]
Federico Garc\'ia Crespi, Julio Alberto Ramos Mart\'inez
\end{center}
\input{supplementary_material_ems.tex}
\end{document}
TEX
run supplementary_standalone.tex; run supplementary_standalone.tex; check supplementary_standalone

cp paper_a_ems.pdf "$PKG/paper_a_ems.pdf"
cp supplementary_standalone.pdf "$PKG/supplementary_material_ems.pdf"
echo "manuscript pages: $(pdfinfo paper_a_ems.pdf | awk '/Pages/{print $2}')"
echo "supplement pages: $(pdfinfo supplementary_standalone.pdf | awk '/Pages/{print $2}')"
echo "overfull boxes (manuscript): $(grep -c Overfull paper_a_ems.log || true)"

# Regenerate the package file manifest (size and SHA-256 of every file).
cd "$PKG"
python3 - <<'PY'
import csv, hashlib
from pathlib import Path
old = {r["file_name"]: r["role_in_submission"] for r in csv.DictReader(open("file_manifest.csv"))}
rows = []
for f in sorted(p for p in Path(".").iterdir() if p.is_file()):
    self_ref = f.name == "file_manifest.csv"
    rows.append({"file_name": f.name,
                 "size_bytes": "n/a" if self_ref else f.stat().st_size,
                 "sha256": "n/a" if self_ref else hashlib.sha256(f.read_bytes()).hexdigest(),
                 "role_in_submission": old.get(f.name, "Package file")})
with open("file_manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file_name", "size_bytes", "sha256", "role_in_submission"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)
print(f"file_manifest.csv: {len(rows)} files")
PY
