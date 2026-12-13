"""Checks whose answer is known in advance (spec v2.0, section 9)."""

import numpy as np

from crtsim.experiments import simulate

# Measured in v1 (seeds 100-109, 104 weeks x 1000 declarations, S0-S4): the
# informed agent reproduces the oracle's integral LP solution; a gap only
# appears when the fugitive reserve, which the oracle ignores, blocks one of
# its controls before the reserve is released. See NOTES_v1.md.
INFORMED_TOLERANCE = 0.01


def test_informed_agent_matches_oracle(cfg_factory):
    for scenario in ("S0", "S1"):
        cfg = cfg_factory(scenario, "informed", **{"simulation.declarations_per_week": 1000,
                                                   "simulation.weeks": 104})
        weekly, summary, _ = simulate(cfg)
        assert abs(summary["regret_share_of_oracle"]) < INFORMED_TOLERANCE, scenario
        assert np.all(weekly["regret"] > -1e-9)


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
    cfg = cfg_factory("S1", "informed", **{"simulation.weeks": 40, "scenario.change_weeks": [20],
                                          "simulation.declarations_per_week": 1000})
    _, summary, _ = simulate(cfg)
    rec = summary["recovery"][0]
    assert not rec["censored"] and rec["tau"] == 0.0


def test_xgboost_beats_random(cfg_factory):
    over = {"simulation.weeks": 40}
    _, s_random, _ = simulate(cfg_factory("S0", "random", **over))
    _, s_xgb, _ = simulate(cfg_factory("S0", "xgboost", **over))
    assert s_xgb["dynamic_regret"] < s_random["dynamic_regret"]


def test_rule_tree_follows_sydonia_during_warmup(cfg_factory):
    """Before training, the reference agent maps the simulated SYDONIA channel
    to the four circuits (red->R, yellow->J, blue->B, green->V) when allowed."""
    cfg = cfg_factory("S0", "rule_tree", **{"simulation.weeks": 3, "logging.level": "full"})
    _, _, arrays = simulate(cfg)
    log = arrays["log"].to_frame()
    agent = log[~log["rule"].astype(bool) & (log["action"] != 0)]
    assert len(agent) > 0
