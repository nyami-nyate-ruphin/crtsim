"""Command-line entry point.

Run a whole experiment (grid of configurations x seeds):
    python scripts/run.py --experiment configs/experiments/exp01_v1_checks.yaml --workers 4

Run a single configuration:
    python scripts/run.py --scenario S1 --agent random --seed 100 --set capacities.vis=0.04

Results go to <project>/results unless --results-dir is given.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # works even without `pip install -e .`

from crtsim.experiments import build_config, run, run_experiment  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import memory_agents  # noqa: E402,F401  (registers xgboost_memory, v2.2)
import practice_agent  # noqa: E402,F401  (registers follow_channel, v2.2)


def parse_set(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="crtsim runner")
    p.add_argument("--experiment", type=Path, help="experiment YAML (grid)")
    p.add_argument("--scenario", default="S0")
    p.add_argument("--agent", default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. capacities.vis=0.04")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    start = time.perf_counter()
    if args.experiment:
        table = run_experiment(args.experiment, workers=args.workers,
                               results_dir=args.results_dir, overwrite=args.overwrite)
        print(f"{len(table)} runs ({int(table['skipped'].sum())} already done) "
              f"in {time.perf_counter() - start:.1f}s")
        return

    overrides = {**parse_set(args.set), "run.seed": args.seed,
                 "run.results_dir": args.results_dir, "run.overwrite": args.overwrite}
    cfg = build_config(ROOT / "configs", args.scenario, args.agent, overrides)
    result = run(cfg)
    s = result.summary
    keys = ("dynamic_regret", "regret_share_of_oracle", "delta_T", "recovery_mean",
            "recovery_censored", "detection_rate", "hidden_green_share_of_fraud",
            "release_days_mean", "forced_reorientations", "coverage_importers_mean",
            "fugitive_fraud_share_recovered")
    print(json.dumps({k: s[k] for k in keys}, indent=2, default=str))
    print(f"-> {result.run_dir}{'  (already done)' if result.skipped else ''}")


if __name__ == "__main__":   # required on Windows for multiprocessing
    main()
