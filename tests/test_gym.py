"""The Gymnasium view and the weekly interface give the same trajectory."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from crtsim.env import GymCustomsEnv  # noqa: E402
from crtsim.experiments import simulate  # noqa: E402
from crtsim.interfaces import V  # noqa: E402

CHANNELS = [3, 0, 2, 0, 1, 0, 2, 0]      # one channel per profile


def test_gym_matches_weekly_interface(cfg_factory):
    cfg = cfg_factory("S1", "static", **{"scenario.change_weeks": [10],
                                        "agent.params": {"profile_channels": CHANNELS}})
    weekly, _, _ = simulate(cfg)

    env = GymCustomsEnv(cfg)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    total, truncated = 0.0, False
    while not truncated:
        a = CHANNELS[obs[0]]
        action = a if info["action_mask"][a] else V
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
    for k, name in enumerate(("n_V", "n_B", "n_J", "n_R")):
        gym_counts = [int((r.actions[~r.by_rule] == k).sum()) for r in env.records]
        assert gym_counts == weekly[name].tolist(), name
    assert np.isclose(total, weekly["reward_realised"].sum())
