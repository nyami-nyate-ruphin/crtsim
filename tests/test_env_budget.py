"""Budget, eqs. (1), (5), (6), (S3), and selective labels, eq. (2)."""

import numpy as np
import pytest

from crtsim.env import CustomsEnv, WeeklyBudget
from crtsim.experiments import simulate
from crtsim.profiles import FixedProfiles
from crtsim.seeding import make_streams
from crtsim.world import World


def test_budget_level_is_zero_only_when_exhausted():
    for levels in (1, 5, 10, 20):
        budget = WeeklyBudget(beta=1.0, levels=levels)
        for capacity in range(1, 60):
            budget.start_week(capacity)
            assert budget.level() == levels
            for remaining in range(capacity, -1, -1):
                budget.remaining = remaining
                assert (budget.level() == 0) == (remaining == 0)
                assert 0 <= budget.level() <= levels


def test_capacity_below_one_is_refused():
    with pytest.raises(ValueError):
        WeeklyBudget(beta=0.01, levels=10).start_week(50)


def test_budget_never_exceeded(cfg_factory):
    # An agent that tries to inspect everything.
    cfg = cfg_factory("S2", "random", **{"agent.params": {"rate": 1.0}, "simulation.poisson_volume": True,
                                          "simulation.declarations_per_week": 800})
    weekly, _, _ = simulate(cfg)
    assert (weekly["n_inspected"] <= weekly["capacity"]).all()
    assert (weekly["n_inspected"] == weekly["capacity"]).all()


def test_forced_releases_are_counted(cfg_factory):
    cfg = cfg_factory("S0", "random", **{"agent.params": {"rate": 1.0}})
    world = World(cfg, make_streams(1))
    env = CustomsEnv(FixedProfiles(cfg.world.n_types, 13), WeeklyBudget(cfg.budget.beta, 10), 0.02)
    obs = env.begin_week(world.week_batch(0))
    while obs is not None:
        obs = env.step(1)   # ignores the budget level on purpose
    _, record = env.end_week()
    assert record.actions.sum() == record.capacity
    assert record.forced.sum() == len(record.actions) - record.capacity


def test_selective_labels(cfg_factory):
    cfg = cfg_factory("S0", "random")
    world = World(cfg, make_streams(3))
    env = CustomsEnv(FixedProfiles(cfg.world.n_types, 13), WeeklyBudget(0.05, 10), 0.02)
    rng = np.random.default_rng(0)
    obs = env.begin_week(world.week_batch(0))
    while obs is not None:
        obs = env.step(int(rng.random() < 0.05))
    feedback, record = env.end_week()
    released = feedback.actions == 0
    assert np.all(feedback.fraud[released] == -1)
    assert np.all(feedback.rewards[released] == 0.0)
    inspected = ~released
    assert np.array_equal(feedback.fraud[inspected], record.fraud[inspected].astype(np.int8))


def test_week_must_be_finished(cfg_factory):
    cfg = cfg_factory()
    world = World(cfg, make_streams(0))
    env = CustomsEnv(FixedProfiles(cfg.world.n_types, 13), WeeklyBudget(0.05, 10), 0.02)
    env.begin_week(world.week_batch(0))
    with pytest.raises(RuntimeError):
        env.end_week()
    with pytest.raises(ValueError):
        env.step(2)
