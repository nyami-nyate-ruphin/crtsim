"""One run = (configuration, seed). The only module that wires all layers.

Output folder (spec, section 11):

    results/<experiment>/<scenario>/<agent>/beta=<beta>/seed=<seed>/
        config_resolved.yaml  meta.json  weekly.csv  summary.json
        truth.npz  decisions.parquet  agent_final.npz

Files are first written to a temporary folder, then renamed: a folder that
exists is always complete. A run whose folder exists with the same
configuration hash is skipped, so an interrupted sweep resumes where it
stopped.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import crtsim
from crtsim.agents import make_agent
from crtsim.audit import DecisionLog
from crtsim.config import Config, config_hash, save_config
from crtsim.env import CustomsEnv, WeeklyBudget
from crtsim.evaluation.metrics import coverage, summarise, week_metrics
from crtsim.evaluation.oracle import oracle_rate
from crtsim.interfaces import AgentContext
from crtsim.profiles import make_profile_model
from crtsim.seeding import make_streams
from crtsim.world import World


@dataclass
class RunResult:
    run_dir: Optional[Path]
    weekly: pd.DataFrame
    summary: dict
    skipped: bool = False


def run_dir_for(cfg: Config) -> Path:
    return (
        Path(cfg.run.results_dir)
        / cfg.run.experiment
        / cfg.scenario.name
        / cfg.agent.name
        / f"beta={cfg.budget.beta:.3f}"
        / f"seed={cfg.run.seed:03d}"
    )


def code_fingerprint() -> str:
    """Hash of the crtsim source files. Results computed by different code are
    never silently reused, even when the configuration is the same."""
    import hashlib

    h = hashlib.sha256()
    package = Path(crtsim.__file__).resolve().parent
    for path in sorted(package.rglob("*.py")):
        h.update(path.relative_to(package).as_posix().encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))   # same on Windows and Linux
    return h.hexdigest()[:12]


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _versions() -> dict:
    import scipy
    versions = {"python": sys.version.split()[0], "crtsim": crtsim.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}
    try:
        import pyarrow
        versions["pyarrow"] = pyarrow.__version__
    except ImportError:
        pass
    return versions


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def _clean_nan(obj):
    """json cannot write NaN in strict mode; store null instead."""
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def simulate(cfg: Config) -> tuple[pd.DataFrame, dict, dict]:
    """Run the simulation in memory. Returns (weekly, summary, arrays)."""
    streams = make_streams(cfg.run.seed)
    world = World(cfg, streams)
    n_types = world.n_types
    profiles = make_profile_model(cfg.profiles, n_types)
    env = CustomsEnv(profiles, WeeklyBudget(cfg.budget.beta, cfg.budget.levels), cfg.world.kappa)

    weeks = cfg.simulation.weeks
    nominal_capacity = math.floor(cfg.budget.beta * cfg.simulation.declarations_per_week) \
        / cfg.simulation.declarations_per_week

    def target_rates(week: int) -> np.ndarray:
        """Oracle rates, given only to the informed (test) agent."""
        _, rho = oracle_rate(world.params(min(week, weeks - 1)), cfg.world.kappa, nominal_capacity)
        return rho

    ctx = AgentContext(
        n_profiles=profiles.n_profiles,
        n_levels=cfg.budget.levels + 1,
        beta=cfg.budget.beta,
        kappa=cfg.world.kappa,
        target_rates=target_rates if cfg.agent.name == "informed" else None,
    )
    agent = make_agent(cfg.agent.name, cfg.agent.params, ctx)
    agent.reset(ctx.n_profiles, ctx.n_levels, streams["agent"])

    log = DecisionLog(cfg.logging.level)
    rows, arrivals, inspections = [], [], []

    for w in range(weeks):
        params = world.params(w)
        obs = env.begin_week(world.week_batch(w))
        while obs is not None:
            obs = env.step(agent.act(obs))
        feedback, record = env.end_week()
        agent.end_of_week(feedback)

        row, arr, insp = week_metrics(record, params, cfg.world.kappa, n_types, agent.estimates())
        # Inspection rate per latent type, for endogenous fraud (no-op in v0).
        type_arrivals = np.bincount(record.types, minlength=n_types)
        type_insp = np.bincount(record.types[record.actions == 1], minlength=n_types)
        world.observe_inspections(w, type_insp / np.maximum(type_arrivals, 1))

        log.add(record)
        rows.append(row)
        arrivals.append(arr)
        inspections.append(insp)

    weekly = pd.DataFrame(rows)
    inspections = np.vstack(inspections)
    weekly["coverage"] = coverage(inspections, cfg.evaluation.coverage_window)
    weekly["cum_regret"] = weekly["regret"].cumsum()

    variation = world.variation_budget()
    summary = summarise(weekly, world.change_weeks, variation,
                        cfg.evaluation.epsilon, cfg.evaluation.smoothing)

    traj = world.trajectories()
    arrays = {
        "truth": {
            **traj,
            "change_weeks": np.asarray(world.change_weeks, dtype=np.int64),
            "variation_budget": np.asarray(variation),
            "arrivals_by_profile": np.vstack(arrivals),
            "inspections_by_profile": inspections,
        },
        "agent": {"policy_table": agent.policy_table()},
        "log": log,
    }
    est = agent.estimates()
    if est is not None:
        arrays["agent"]["estimates"] = np.asarray(est)
    return weekly, summary, arrays


def run(cfg: Config, write: bool = True) -> RunResult:
    """Simulate one configuration and (optionally) save everything."""
    digest = config_hash(cfg)
    code = code_fingerprint()
    out = run_dir_for(cfg)

    if write and out.exists():
        meta_path = out / "meta.json"
        if meta_path.exists() and not cfg.run.overwrite:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            same_cfg = meta.get("config_hash") == digest
            same_code = meta.get("code_fingerprint") == code
            if same_cfg and same_code:
                weekly = pd.read_csv(out / "weekly.csv")
                summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
                return RunResult(out, weekly, summary, skipped=True)
            what = "configuration" if not same_cfg else "code version"
            raise FileExistsError(
                f"{out} holds results of a different {what}. "
                "Use --overwrite (run.overwrite=true) or another results folder."
            )
        shutil.rmtree(out)

    started = time.perf_counter()
    weekly, summary, arrays = simulate(cfg)
    duration = time.perf_counter() - started

    if not write:
        return RunResult(None, weekly, summary)

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    save_config(cfg, tmp / "config_resolved.yaml")
    meta = {
        "config_hash": digest,
        "code_fingerprint": code,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_s": round(duration, 3),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "platform": platform.platform(),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    weekly.to_csv(tmp / "weekly.csv", index=False)
    (tmp / "summary.json").write_text(
        json.dumps(_clean_nan(summary), indent=2, default=_json_default), encoding="utf-8"
    )
    np.savez_compressed(tmp / "truth.npz", **arrays["truth"])
    np.savez_compressed(tmp / "agent_final.npz", **arrays["agent"])
    arrays["log"].write(tmp)

    os.replace(tmp, out)
    return RunResult(out, weekly, summary)
