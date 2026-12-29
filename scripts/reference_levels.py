"""Policy-independent reference: the value of knowing the fraud map but not the parties.

    python scripts/reference_levels.py --start 300 --count 70 --out figures/v22/reference_levels.csv

The oracle knows the hidden traits of each importer and broker. The profile
reference knows, each week, the true mean gain of every channel in every
profile (current rates, amounts, detection) but nothing about the parties. It
solves the same weekly programme, under the same capacities and legal masks,
on these profile means, and is valued with the true gains. Its regret is the
part of the oracle's advantage that knowledge of the parties explains.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from crtsim.env.factory import build_environment
from crtsim.env.legal_rules import legal_masks
from crtsim.evaluation.oracle import weekly_lp
from crtsim.experiments.sweep import build_config

ROOT = Path(__file__).resolve().parents[1]


def one(args: tuple[str, int]) -> dict:
    scenario, seed = args
    cfg = build_config(ROOT / "configs", scenario, "random", {"run.seed": seed})
    world, env = build_environment(cfg)
    oracle = profile = 0.0
    for w in range(cfg.simulation.weeks):
        batch = world.week_batch(w)
        obs = env.begin_week(batch)
        dec = env.decision_indices()
        legal = legal_masks(batch.regimes[dec], env.presumed_fugitive_flags()[dec])
        g, c = batch.gains[dec], batch.types[dec]
        value, _ = weekly_lp(g, legal, env.capacities.agent_total)
        count = np.bincount(c, minlength=cfg.world.n_types)
        mean = np.column_stack([np.bincount(c, weights=g[:, a], minlength=cfg.world.n_types)
                                / np.maximum(count, 1) for a in range(4)])
        _, x = weekly_lp(mean[c], legal, env.capacities.agent_total)
        oracle += value
        profile += float((g * x).sum())
        while obs is not None:          # the registry only needs the flow: release everything
            obs = env.step(0)
        env.end_week()
    return {"scenario": scenario, "seed": seed, "oracle": oracle,
            "regret_profile_reference": 100 * (oracle - profile) / oracle}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=300)
    ap.add_argument("--count", type=int, default=70)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("figures/v22/reference_levels.csv"))
    a = ap.parse_args()
    jobs = [(s, k) for s in ("S0", "S1", "S2", "S3", "S4") for k in range(a.start, a.start + a.count)]
    with ProcessPoolExecutor(a.workers) as pool:
        table = pd.DataFrame(pool.map(one, jobs, chunksize=4))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print(table.groupby("scenario").regret_profile_reference.agg(["mean", "std", "count"]).round(1))


if __name__ == "__main__":
    main()
