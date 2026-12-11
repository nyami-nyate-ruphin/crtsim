"""The Gymnasium view and the weekly interface give the same trajectory."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from crtsim.env import GymCustomsEnv  # noqa: E402
from crtsim.experiments import simulate  # noqa: E402


def test_gym_matches_weekly_interface(cfg_factory):
    cfg_base = cfg_factory("S1", "random", **{"scenario.change_weeks": [10]})
    C, L = cfg_base.world.n_types, cfg_base.budget.levels + 1
    table = np.zeros((C, L))
    table[[0, 3, 5], 1:] = 1.0            # inspect three profiles while budget lasts
    cfg = cfg_factory("S1", "random", **{"scenario.change_weeks": [10],
                                        "agent.name": "table",
                                        "agent.params": {"table": table.tolist()}})
    weekly, _, _ = simulate(cfg)

    env = GymCustomsEnv(cfg)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    total, truncated = 0.0, False
    while not truncated:
        action = int(table[obs[0], obs[1]] >= 0.5)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
    gym_inspected = [int(r.actions.sum()) for r in env.records]

    assert gym_inspected == weekly["n_inspected"].tolist()
    assert np.isclose(total, weekly["reward_realised"].sum())
