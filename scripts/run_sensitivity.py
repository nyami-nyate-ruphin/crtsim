"""One-at-a-time sensitivity of the equal-memory contrast in S2 (ANALYSIS_PLAN_v2.2.md, part C).

    python scripts/run_sensitivity.py --workers 2

Each setting is stored as its own experiment, results/exp10_sensitivity/<setting>/...
Policy settings are not tuned again for any value.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import memory_agents  # noqa: F401  (registers xgboost_memory)
from crtsim.experiments.runner import run
from crtsim.experiments.sweep import build_config

ROOT = Path(__file__).resolve().parents[1]
COLL = {"B": [0.7, 0.5, 0.4, 0.6], "J": [0.6, 0.3, 0.2, 0.5], "R": [0.8, 0.85, 0.9, 0.6]}
ALONE = {"B": [0.7, 0.5, 0.3, 0.6], "J": [0.35, 0.2, 0.15, 0.3], "R": [0.75, 0.85, 0.9, 0.5]}


def detection(k: float) -> dict:
    s = lambda t: {a: [min(1.0, round(k * v, 4)) for v in row] for a, row in t.items()}
    return {"channels.detection_collusion": s(COLL), "channels.detection_importer_only": s(ALONE)}


def costs(k: float) -> dict:
    return {"channels.kappa": [0.0, 0.02 * k, 0.01 * k, 0.03 * k], "channels.omega": 0.002 * k}


def capacity(k: float) -> dict:
    return {"capacities.doc": 0.12 * k, "capacities.vis": 0.06 * k, "capacities.pca": 0.01 * k}


SETTINGS = {
    "base": {},
    "capacity_x0.5": capacity(0.5), "capacity_x1.5": capacity(1.5),
    "fraud_rate_2pct": {"world.fraud_rate": 0.02}, "fraud_rate_8pct": {"world.fraud_rate": 0.08},
    "detection_x0.7": detection(0.7), "detection_x1.3": detection(1.3),
    "audit_delay_13w": {"labels.pca_delay_weeks": 13}, "audit_delay_52w": {"labels.pca_delay_weeks": 52},
    "costs_x0.5": costs(0.5), "costs_x2": costs(2.0),
    "change_size_0.25": {"scenario.delta": 0.25}, "change_size_1.0": {"scenario.delta": 1.0},
}


def one(job) -> str:
    setting, agent, seed, results = job
    cfg = build_config(ROOT / "configs", "S2", agent, {
        **SETTINGS[setting], "run.seed": seed, "run.results_dir": results,
        "run.experiment": f"exp10_sensitivity/{setting}", "logging.level": "none"})
    run(cfg)
    return setting


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--start", type=int, default=400)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    jobs = [(s, ag, k, a.results_dir) for k in range(a.start, a.start + a.count)
            for s in SETTINGS for ag in ("bandit_fair", "xgboost_dual_memory")]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(one, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done", flush=True)


if __name__ == "__main__":
    main()
