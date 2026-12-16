#!/usr/bin/env python3
"""Regenerate the Paper A threshold figure with the manuscript's "low-variance" wording.

Only the visible labels change ("collapse" -> "low-variance"); data, layout and
plotting code are those of the existing builders:
- figure_threshold_sensitivity.pdf: ``plot_thresholds`` from
  ``scripts/build_paper_a_four_models.py`` on
  ``evidence/paper_a/four_model_revision/threshold_sensitivity.csv``.
The station map is not regenerated here: the canonical version is the one in
the Overleaf project, which already uses the low-variance wording.

Usage: python scripts/22_relabel_low_variance_figures.py --package submission_package/ems
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/paper_a/four_model_revision"


def threshold_figure(package: Path) -> None:
    builder = runpy.run_path(str(ROOT / "scripts/build_paper_a_four_models.py"))
    sensitivity = pd.read_csv(EVIDENCE / "threshold_sensitivity.csv", float_precision="round_trip")
    builder["plot_thresholds"](sensitivity, package)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", type=Path, required=True)
    args = ap.parse_args()
    args.package.mkdir(parents=True, exist_ok=True)
    threshold_figure(args.package)


if __name__ == "__main__":
    main()
