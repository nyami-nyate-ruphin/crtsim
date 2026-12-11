"""Sanity checks whose answer is known in advance (spec, section 9)."""

import numpy as np

from crtsim.experiments import simulate
from crtsim.evaluation.oracle import expected_gain
from crtsim.seeding import make_streams
from crtsim.world import World

# Measured in v0 (spec, section 9 said: "fixed after measurement in v0").
# Over seeds 100-109, 104 weeks of 1000 declarations, the informed agent loses
# 2-6 % of the oracle value: the cost of deciding online without knowing the
# rest of the week. The bound below leaves room for small test settings.
INFORMED_TOLERANCE = 0.08


def test_informed_agent_is_close_to_oracle(cfg_factory):
    for beta in (0.01, 0.05, 0.10):
        cfg = cfg_factory("S0", "informed", **{"budget.beta": beta,
                                              "simulation.declarations_per_week": 1000})
        _, summary, _ = simulate(cfg)
        assert 0 <= summary["regret_share_of_oracle"] < INFORMED_TOLERANCE, beta


def test_non_binding_budget_gives_zero_mean_regret(cfg_factory):
    """With beta above the share of profitable types, the oracle inspects every
    profitable type and the informed agent does the same: the regret is pure
    arrival noise, with mean close to zero."""
    cfg = cfg_factory("S0", "informed", **{"budget.beta": 0.9, "simulation.weeks": 60})
    world = World(cfg, make_streams(cfg.run.seed))
    params = world.params(0)
    profitable_share = params.q[expected_gain(params, cfg.world.kappa) > 0].sum()
    assert profitable_share < 0.9
    weekly, summary, _ = simulate(cfg)
    assert weekly["n_forced"].sum() == 0
    assert abs(summary["regret_share_of_oracle"]) < 0.02


def test_random_agent_regret_is_linear(cfg_factory):
    cfg = cfg_factory("S0", "random", **{"simulation.weeks": 80})
    weekly, summary, _ = simulate(cfg)
    assert summary["dynamic_regret"] > 0
    cum = weekly["cum_regret"].to_numpy()
    weeks = np.arange(1, len(cum) + 1)
    slope, intercept = np.polyfit(weeks, cum, 1)
    fitted = slope * weeks + intercept
    r2 = 1 - ((cum - fitted) ** 2).sum() / ((cum - cum.mean()) ** 2).sum()
    assert slope > 0 and r2 > 0.99


def test_informed_agent_recovers_immediately(cfg_factory):
    """The informed agent knows the new regime: recovery time 0 after a rupture."""
    cfg = cfg_factory("S1", "informed", **{"simulation.weeks": 40, "scenario.change_weeks": [20],
                                          "simulation.declarations_per_week": 1000})
    _, summary, _ = simulate(cfg)
    rec = summary["recovery"][0]
    assert not rec["censored"] and rec["tau"] == 0.0
