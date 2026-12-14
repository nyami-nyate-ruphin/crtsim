"""Experiment grids: one YAML file expands into many (config, seed) runs.

Example (configs/experiments/exp00_v0_checks.yaml):

    experiment: exp00_v0_checks
    base: base.yaml
    grid:
      scenario: [S0, S1, S2, S3, S4]   # files in configs/scenarios/
      agent: [random, informed]        # files in configs/agents/
      capacities.vis: [0.04, 0.06]     # any dotted key
    seeds: {start: 100, count: 20}
    set: {simulation.weeks: 104}       # fixed overrides (optional)

Paths are relative to the `configs/` folder that contains `experiments/`.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import pandas as pd

from crtsim.config import (
    Config,
    ConfigError,
    apply_overrides,
    config_from_dict,
    deep_merge,
    read_yaml,
)
from crtsim.experiments.runner import run


def build_config(
    configs_root: Path,
    scenario: str,
    agent: str,
    overrides: Optional[dict] = None,
    base: str = "base.yaml",
) -> Config:
    """base.yaml + scenarios/<scenario>.yaml + agents/<agent>.yaml + overrides."""
    root = Path(configs_root)
    data = read_yaml(root / base)
    data = deep_merge(data, read_yaml(root / "scenarios" / f"{scenario}.yaml"))
    data = deep_merge(data, read_yaml(root / "agents" / f"{agent}.yaml"))
    data = apply_overrides(data, overrides)
    return config_from_dict(data)


def expand_experiment(path: str | Path, results_dir: Optional[str] = None,
                      overwrite: bool = False) -> list[Config]:
    path = Path(path)
    spec = read_yaml(path)
    root = path.resolve().parent.parent
    name = spec.get("experiment") or path.stem
    grid = dict(spec.get("grid") or {})
    scenarios = grid.pop("scenario", ["S0"])
    agents = grid.pop("agent", ["random"])
    seeds_spec = spec.get("seeds") or {"start": 0, "count": 1}
    seeds = range(int(seeds_spec["start"]), int(seeds_spec["start"]) + int(seeds_spec["count"]))
    fixed = dict(spec.get("set") or {})

    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys))) if keys else [()]
    configs = []
    for scenario, agent, combo, seed in itertools.product(scenarios, agents, combos, seeds):
        overrides = {**fixed, **dict(zip(keys, combo)),
                     "run.seed": seed, "run.experiment": name, "run.overwrite": overwrite}
        # variants of an agent's parameters (ablations) get their own results folder
        variant = [f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo) if k.startswith("agent.params.")]
        if variant and "agent.label" not in overrides:
            overrides["agent.label"] = ",".join(variant)
        if results_dir is not None:
            overrides["run.results_dir"] = results_dir
        try:
            configs.append(build_config(root, scenario, agent, overrides, spec.get("base", "base.yaml")))
        except ConfigError as err:
            raise ConfigError(f"[{scenario}/{agent}/{combo}/seed={seed}] {err}") from err
    return configs


def _run_one(cfg: Config) -> dict:
    result = run(cfg)
    s = result.summary
    return {
        "scenario": cfg.scenario.name,
        "agent": cfg.agent.name,
        "cap_doc": cfg.capacities.doc, "cap_vis": cfg.capacities.vis, "cap_pca": cfg.capacities.pca,
        "seed": cfg.run.seed,
        "dynamic_regret": s["dynamic_regret"],
        "regret_share_of_oracle": s["regret_share_of_oracle"],
        "delta_T": s["delta_T"],
        "recovery_mean": s["recovery_mean"],
        "recovery_censored": s["recovery_censored"],
        "forced": s["forced_reorientations"],
        "hidden_green_share": s["hidden_green_share_of_fraud"],
        "release_days_mean": s["release_days_mean"],
        "coverage_importers": s["coverage_importers_mean"],
        "skipped": result.skipped,
        "run_dir": str(result.run_dir),
    }


def run_experiment(path: str | Path, workers: int = 1, results_dir: Optional[str] = None,
                   overwrite: bool = False, progress: bool = True) -> pd.DataFrame:
    """Run every configuration of an experiment file; return one row per run."""
    configs = expand_experiment(path, results_dir, overwrite)
    rows: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(_run_one, configs, chunksize=4), 1):
                rows.append(row)
                if progress and (i % 10 == 0 or i == len(configs)):
                    print(f"  {i}/{len(configs)} runs done", flush=True)
    else:
        for i, cfg in enumerate(configs, 1):
            rows.append(_run_one(cfg))
            if progress and (i % 10 == 0 or i == len(configs)):
                print(f"  {i}/{len(configs)} runs done", flush=True)
    table = pd.DataFrame(rows)
    if len(configs):
        out = Path(configs[0].run.results_dir) / configs[0].run.experiment / "runs.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    return table
