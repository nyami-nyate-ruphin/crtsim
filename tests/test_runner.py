"""Reproducibility (principles P4 and P5): determinism, resumption, CRN."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from crtsim.experiments import run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npz_equal(a, b):
    with np.load(a) as x, np.load(b) as y:
        return set(x) == set(y) and all(np.array_equal(x[k], y[k]) for k in x)


def test_same_config_same_files(cfg_factory, tmp_path):
    a = run(cfg_factory("S1", "random", **{"run.results_dir": str(tmp_path / "a"),
                                          "scenario.change_weeks": [15]}))
    b = run(cfg_factory("S1", "random", **{"run.results_dir": str(tmp_path / "b"),
                                          "scenario.change_weeks": [15]}))
    for name in ("weekly.csv", "summary.json"):
        assert digest(a.run_dir / name) == digest(b.run_dir / name), name
    meta_a = json.loads((a.run_dir / "meta.json").read_text())
    meta_b = json.loads((b.run_dir / "meta.json").read_text())
    assert meta_a["config_hash"] == meta_b["config_hash"]   # only results_dir differs
    assert npz_equal(a.run_dir / "truth.npz", b.run_dir / "truth.npz")
    assert pd.read_parquet(a.run_dir / "decisions.parquet").equals(
        pd.read_parquet(b.run_dir / "decisions.parquet"))


def test_existing_run_is_skipped_and_mismatch_refused(cfg_factory, tmp_path):
    cfg = cfg_factory(**{"run.results_dir": str(tmp_path)})
    first = run(cfg)
    second = run(cfg)
    assert not first.skipped and second.skipped
    meta = json.loads((first.run_dir / "meta.json").read_text())
    meta["config_hash"] = "something-else"
    (first.run_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(FileExistsError):
        run(cfg)


def test_agents_face_the_same_declarations(cfg_factory):
    """Common random numbers: same arrivals and same fraud for every agent."""
    from crtsim.experiments import simulate

    w_random, _, _ = simulate(cfg_factory("S2", "random"))
    w_informed, _, _ = simulate(cfg_factory("S2", "informed"))
    for col in ("n_arrivals", "n_fraud_total", "oracle", "capacity"):
        assert np.array_equal(w_random[col].to_numpy(), w_informed[col].to_numpy()), col


def test_output_files(cfg_factory, tmp_path):
    res = run(cfg_factory(**{"run.results_dir": str(tmp_path)}))
    names = {p.name for p in res.run_dir.iterdir()}
    assert {"config_resolved.yaml", "meta.json", "weekly.csv", "summary.json",
            "truth.npz", "agent_final.npz", "decisions.parquet"} <= names
    log = pd.read_parquet(res.run_dir / "decisions.parquet")
    assert list(log.columns) == ["t", "declaration_id", "week", "profile", "version",
                                 "budget_level", "lambda", "rule", "action", "forced"]
    assert len(log) == res.weekly["n_arrivals"].sum()
    assert log["declaration_id"].is_unique
