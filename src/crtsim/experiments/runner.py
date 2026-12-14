"""One run = (configuration, seed). The only module that wires all layers.

Output folder (spec, section 11):

    results/<experiment>/<scenario>/<agent>[~<label>]/cap=<doc>-<vis>-<pca>/seed=<seed>/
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
from crtsim.config import Config, config_hash, save_config, source_table
from crtsim.env.factory import build_environment
from crtsim.env.legal_rules import legal_masks
from crtsim.evaluation.metrics import CoverageTracker, summarise, true_cell_rates, week_metrics
from crtsim.evaluation.oracle import weekly_lp
from crtsim.interfaces import AgentContext
from crtsim.seeding import make_streams
from crtsim.world.generator import FEATURE_NAMES
from crtsim.world.outcomes import detection_tables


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
        / (f"{cfg.agent.name}~{cfg.agent.label}" if cfg.agent.label else cfg.agent.name)
        / f"cap={cfg.capacities.doc:.3f}-{cfg.capacities.vis:.3f}-{cfg.capacities.pca:.3f}"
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
    world, env = build_environment(cfg, streams=streams)
    ch = cfg.channels
    det = detection_tables(ch)
    detection_mean = tuple(float(det[:, a, :].mean()) for a in range(4))

    oracle_choice: dict[int, int] = {}

    def oracle_action() -> int:
        """Test-only hook for the informed agent: the oracle's channel for the current declaration."""
        return oracle_choice[env.current_index()]

    ctx = AgentContext(
        n_profiles=cfg.world.n_types,
        n_levels=cfg.capacities.levels + 1,
        n_features=len(FEATURE_NAMES),
        capacity_shares=(cfg.capacities.doc, cfg.capacities.vis, cfg.capacities.pca),
        kappa=tuple(ch.kappa),
        tau_days=tuple(ch.tau_days),
        omega=ch.omega,
        detection_mean=detection_mean,
        oracle_action=oracle_action if cfg.agent.name == "informed" else None,
    )
    agent = make_agent(cfg.agent.name, cfg.agent.params)
    agent.reset(ctx, streams["agent"])

    log = DecisionLog(cfg.logging.level)
    coverage = CoverageTracker(cfg.evaluation.coverage_window)
    rows = []
    for w in range(cfg.simulation.weeks):
        batch = world.week_batch(w)
        obs = env.begin_week(batch)
        dec = env.decision_indices()
        fug = env.presumed_fugitive_flags()
        legal = legal_masks(batch.regimes[dec], fug[dec])
        value, x = weekly_lp(batch.gains[dec], legal, env.capacities.agent_total)
        oracle_choice.clear()
        oracle_choice.update(zip(dec.tolist(), x.argmax(axis=1).tolist()))
        prices = getattr(agent, "prices", None)
        lam = prices() if prices is not None else None          # prices used this week
        while obs is not None:
            obs = env.step(agent.act(obs))
        feedback, record = env.end_week()
        flags = getattr(agent, "explored_flags", None)
        explored = None
        random_cost = random_gain = 0.0
        if flags is not None:
            explored = np.zeros(batch.size, dtype=bool)
            explored[dec] = flags()
            cf_fn = getattr(agent, "counterfactual_actions", None)
            if cf_fn is not None:
                cf = np.full(batch.size, -1, dtype=np.int64)
                cf[dec] = cf_fn()
                idx = np.flatnonzero(explored & (cf >= 0))
                taken = record.actions[idx]
                # direct cost: expected gain the agent's own choice would have had,
                # minus that of the random control (true gains, known to the simulator)
                random_gain = float(batch.gains[idx, taken].sum())
                random_cost = float(batch.gains[idx, cf[idx]].sum()) - random_gain
        n_alarms = len(agent.alarms())
        agent.end_of_week(feedback)
        alarm = len(agent.alarms()) > n_alarms
        row = week_metrics(record, value, agent.estimates(),
                           true_cell_rates(batch, cfg.world.n_types), alarm, lam,
                           int(explored.sum()) if explored is not None else 0)
        row["random_cost"], row["random_gain"] = random_cost, random_gain
        row["coverage_importers"], row["coverage_brokers"] = coverage.add(record)
        rows.append(row)
        log.add(record, lam=lam, explored=explored)

    weekly = pd.DataFrame(rows)
    weekly["cum_regret"] = weekly["regret"].cumsum()
    variation = world.variation_budget()
    summary = summarise(weekly, world.change_weeks, variation,
                        cfg.evaluation.epsilon, cfg.evaluation.smoothing,
                        cfg.evaluation.reference_weeks,
                        cfg.scenario.drift_length if cfg.scenario.kind == "drift" else 0,
                        cfg.evaluation.detection_window)
    pop = world.operators
    arrays = {
        "truth": {
            **world.trajectories(),
            "change_weeks": np.asarray(world.change_weeks, dtype=np.int64),
            "variation_budget": np.asarray(variation),
            "importer_type": pop.importer_type.astype(np.int8),
            "importer_birth": pop.birth,
            "broker_collusion": pop.broker_collusion,
        },
        "agent": {},
        "log": log,
    }
    table = agent.policy_table()
    if table is not None:
        arrays["agent"]["policy_table"] = np.asarray(table)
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
    pd.DataFrame(source_table(cfg)).to_csv(tmp / "sources.csv", index=False)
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
    if arrays["agent"]:
        np.savez_compressed(tmp / "agent_final.npz", **arrays["agent"])
    arrays["log"].write(tmp)

    os.replace(tmp, out)
    return RunResult(out, weekly, summary)
