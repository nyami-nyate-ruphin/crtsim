"""Reproducibility (principles P4 and P5): determinism, resumption, CRN, outputs."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from crtsim.audit.decision_log import COLUMNS
from crtsim.experiments import run, simulate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npz_equal(a, b):
    with np.load(a) as x, np.load(b) as y:
        return set(x) == set(y) and all(np.array_equal(x[k], y[k]) for k in x)


def test_same_config_same_files(cfg_factory, tmp_path):
    over = {"scenario.change_weeks": [15]}
    a = run(cfg_factory("S1", "random", **over, **{"run.results_dir": str(tmp_path / "a")}))
    b = run(cfg_factory("S1", "random", **over, **{"run.results_dir": str(tmp_path / "b")}))
    for name in ("weekly.csv", "summary.json", "sources.csv"):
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
    """Common random numbers: same arrivals, fraud and oracle for every agent
    as long as operator records evolve the same way (week 0 always)."""
    w_random, _, _ = simulate(cfg_factory("S2", "random"))
    w_static, _, _ = simulate(cfg_factory("S2", "static",
                                          **{"agent.params": {"profile_channels": [0] * 8}}))
    for col in ("n_arrivals", "n_mandatory_red", "fraud_value_total", "fraud_count_total",
                "hidden_green_fraud", "fugitive_declarations"):
        assert np.array_equal(w_random[col].to_numpy(), w_static[col].to_numpy()), col
    assert w_random["oracle"].iloc[0] == w_static["oracle"].iloc[0]


def test_output_files(cfg_factory, tmp_path):
    res = run(cfg_factory(**{"run.results_dir": str(tmp_path)}))
    names = {p.name for p in res.run_dir.iterdir()}
    assert {"config_resolved.yaml", "meta.json", "weekly.csv", "summary.json",
            "truth.npz", "decisions.parquet", "sources.csv"} <= names
    assert res.run_dir.parent.name.startswith("cap=")
    log = pd.read_parquet(res.run_dir / "decisions.parquet")
    assert tuple(log.columns) == COLUMNS
    assert len(log) == res.weekly["n_arrivals"].sum()
    assert log["declaration_id"].is_unique
    rule = log["rule"].astype(bool)
    assert (log.loc[rule, "action"] == 3).all()
    sources = pd.read_csv(res.run_dir / "sources.csv")
    assert {"section", "parameter", "value", "source"} <= set(sources.columns)
