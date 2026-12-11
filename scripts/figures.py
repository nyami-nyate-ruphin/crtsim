"""Figures and tables of an experiment, from saved results only.

    python scripts/figures.py results/exp00_v0_checks

Writes to <project>/figures/<experiment>/:
    cumulative_regret_beta=<b>.png/.pdf/.csv   (one per budget)
    summary_table.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crtsim.viz.figures import (  # noqa: E402
    load_summaries,
    load_weekly,
    plot_cumulative_regret,
    summary_table,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("experiment_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    exp = args.experiment_dir
    out = args.out or ROOT / "figures" / exp.name
    out.mkdir(parents=True, exist_ok=True)

    weekly = load_weekly(exp)
    summaries = load_summaries(exp)
    table = summary_table(summaries)
    table.to_csv(out / "summary_table.csv", index=False)

    # Regime changes per scenario, read from one saved run.
    changes = {}
    for sc in summaries["scenario"].unique():
        any_run = next((exp / sc).glob("*/beta=*/seed=*/truth.npz"))
        with np.load(any_run) as truth:
            changes[sc] = truth["change_weeks"].tolist()

    for beta in sorted(weekly["beta"].unique()):
        path = plot_cumulative_regret(weekly, beta, out / f"cumulative_regret_beta={beta:g}", changes)
        print("wrote", path)
    print("wrote", out / "summary_table.csv")


if __name__ == "__main__":
    main()
