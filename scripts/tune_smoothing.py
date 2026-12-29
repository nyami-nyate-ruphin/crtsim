"""Price smoothing of XGBoost-dual with memory, on the tuning seeds and scenarios of v2.1
(seeds 1-4, S0 and S1, lowest mean regret). The bandit's was tuned in v2.1; XGBoost's was not."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import memory_agents  # noqa: F401  (registers the agent)
from crtsim.experiments.runner import simulate
from crtsim.experiments.sweep import build_config

ROOT = Path(__file__).resolve().parents[1]


def one(job):
    smoothing, sc, seed = job
    cfg = build_config(ROOT / "configs", sc, "xgboost_dual_memory", {
        "agent.params.adaptation.price_smoothing": smoothing, "run.seed": seed, "logging.level": "none"})
    _, s, _ = simulate(cfg)
    return {"price_smoothing": smoothing, "scenario": sc, "seed": seed, "regret": 100 * s["regret_share_of_oracle"]}


if __name__ == "__main__":
    jobs = [(v, sc, k) for v in (0.5, 1.0) for sc in ("S0", "S1") for k in (1, 2, 3, 4)]
    with ProcessPoolExecutor(2) as pool:
        t = pd.DataFrame(pool.map(one, jobs))
    t.to_csv(ROOT / "tuning" / "tuning_smoothing_v2.2.csv", index=False)
    print(t.groupby("price_smoothing").regret.agg(["mean", "std", "count"]).round(2))
