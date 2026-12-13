"""Reference agents (spec v2.0, section 8): registry, admissible actions, determinism."""

import numpy as np
import pytest

from crtsim.agents import REGISTRY, make_agent
from crtsim.experiments import simulate

PARAMS = {"static": {"profile_channels": [3, 2, 1, 0, 0, 0, 0, 0]}}


@pytest.mark.parametrize("name", ["random", "informed", "static", "rule_tree", "xgboost"])
def test_agent_runs_without_forced_actions(cfg_factory, name):
    over = {"simulation.weeks": 12}
    if name in PARAMS:
        over["agent.params"] = PARAMS[name]
    weekly, summary, _ = simulate(cfg_factory("S0", name, **over))
    assert weekly["n_forced"].sum() == 0
    assert np.isfinite(summary["dynamic_regret"])
    again, _, _ = simulate(cfg_factory("S0", name, **over))
    assert weekly.equals(again)


def test_registry():
    assert {"random", "informed", "static", "rule_tree", "xgboost"} <= set(REGISTRY)
    with pytest.raises(ValueError):
        make_agent("no_such_agent", {})
