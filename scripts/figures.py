"""Figures and tables of an experiment, from saved results only.

    python scripts/figures.py results/exp01_v1_checks

Writes to <project>/figures/<experiment>/:
    cumulative_regret_cap=<doc>-<vis>-<pca>.png/.pdf/.csv   (one per capacity set)
    operational_cap=<doc>-<vis>-<pca>.png/.pdf/.csv
    summary_table.csv
    recovery_table.csv   (one row per scenario and agent, eq. 19b)
    ablation.png/.pdf/.csv   (experiments whose agents carry a variant label)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crtsim.viz.figures import (  # noqa: E402
    load_recovery,
    load_summaries,
    load_weekly,
    plot_cumulative_regret,
    plot_ablation,
    plot_operational,
    recovery_table,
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
    recovery_table(load_recovery(exp)).to_csv(out / "recovery_table.csv", index=False)

    # Regime changes per scenario, read from one saved run.
    changes = {}
    for sc in summaries["scenario"].unique():
        any_run = next((exp / sc).glob("*/cap=*/seed=*/truth.npz"))
        with np.load(any_run) as truth:
            changes[sc] = truth["change_weeks"].tolist()

    if summaries["agent"].str.contains("~").any():          # an ablation
        print("wrote", plot_ablation(summaries, out / "ablation"))
        return

    for cap in sorted(weekly["cap"].unique()):
        print("wrote", plot_cumulative_regret(weekly, cap, out / f"cumulative_regret_cap={cap}", changes))
        print("wrote", plot_operational(summaries, cap, out / f"operational_cap={cap}"))
    print("wrote", out / "summary_table.csv")
    print("wrote", out / "recovery_table.csv")


if __name__ == "__main__":
    main()
