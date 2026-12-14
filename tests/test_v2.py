"""v2: adaptation mechanisms, prices, delayed learning, learning agents (spec v2.0, 8-9)."""

import numpy as np
import pytest

from crtsim.agents.adaptation import Adaptation, AdaptationConfig, dual_prices, hajek, psi
from crtsim.evaluation.metrics import detection_delays
from crtsim.experiments import simulate


def test_ipw_estimate_is_unbiased():
    """Random controls with known selection probabilities and imperfect
    detection: over 2 000 draws the mean estimate is within 3 standard errors
    of the true fraud rate (spec v2.0, section 9)."""
    rng = np.random.default_rng(0)
    n, p_true = 400, 0.06
    pi = rng.uniform(0.05, 0.3, n)                   # selection probability per declaration
    d = rng.choice([0.5, 0.8], n)                    # detection of the channel used
    fraud = rng.random(n) < p_true                   # one fixed population
    truth = fraud.mean()
    est = []
    for _ in range(2000):
        picked = rng.random(n) < pi
        found = fraud & (rng.random(n) < d)
        est.append(hajek(found[picked], pi[picked], d[picked]))
    est = np.asarray(est)
    se = est.std(ddof=1) / np.sqrt(len(est))
    assert abs(est.mean() - truth) < 3 * se + 2e-3   # Hajek: ratio bias O(1/n)


def test_psi_flat_when_stationary_and_positive_after_rupture():
    rng = np.random.default_rng(1)
    q = np.array([0.30, 0.20, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05])
    ref = rng.multinomial(8000, q)
    same = [psi(rng.multinomial(1000, q), ref) for _ in range(200)]
    assert np.quantile(same, 0.99) < 0.05             # well below the alarm threshold 0.10
    moved = q[[6, 7, 2, 3, 4, 5, 0, 1]]               # half the profiles exchange their shares
    assert psi(rng.multinomial(1000, moved), ref) > 0.10


def test_dual_prices_clear_a_single_resource():
    """Three declarations want a documentary check, capacity 1: the price lies
    between the second and the first score; other resources are free."""
    scores = np.array([[0.0, -1, 0.5, -1], [0.0, -1, 0.3, -1], [0.0, -1, 0.1, -1]])
    legal = np.ones((3, 4), dtype=bool)
    lam = dual_prices(scores, legal, (1, 5, 5))
    assert 0.3 - 1e-9 <= lam[0] <= 0.5 + 1e-9
    assert np.allclose(lam[1:], 0.0)


def test_detection_delays_by_hand():
    delays, stats = detection_delays([3, 12, 40], [10, 30], horizon=60, window=8)
    assert delays[0]["delay"] == 2.0 and not delays[0]["censored"]
    assert delays[1]["delay"] == 10.0                 # first alarm after week 30 is 40
    assert stats["alarms"] == 3 and stats["false_alarms"] == 2   # weeks 3 and 40


class _Ctx:
    n_profiles = 4
    capacity_shares = (0.12, 0.06, 0.01)
    kappa = (0.0, 0.02, 0.01, 0.03)
    tau_days = (0.0, 0.0, 1.0, 3.0)
    omega = 0.002
    detection_mean = (0.0, 0.6, 0.5, 0.8)


def test_ablation_switches():
    rng = np.random.default_rng(0)
    off = Adaptation(AdaptationConfig(memory=False, alarm=False, exploration=False), _Ctx(), rng)
    assert off.gamma() == 1.0 and off.explore_probability() == 0.0
    on = Adaptation(AdaptationConfig(), _Ctx(), rng)
    assert on.gamma() == 0.97
    # epsilon of each resource: q = epsilon (doc + pca)
    assert np.isclose(on.explore_probability(), 0.02 * 0.13)
    on.alarm_until, on.week = 5, 3
    assert on.gamma() == 0.80 and np.isclose(on.explore_probability(), 0.05 * 0.13)


def test_bandit_learns_only_from_revealed_results(cfg_factory, monkeypatch):
    """Blue results reach the agent exactly pca_delay weeks after the decision,
    yellow and red the same week, green never."""
    seen = []
    original = Adaptation.end_week

    def spy(self, feedback):
        out = original(self, feedback)
        seen.extend((feedback.week, a, age) for _o, a, _r, _i, age, _e in out)
        return out

    monkeypatch.setattr(Adaptation, "end_week", spy)
    simulate(cfg_factory("S0", "bandit", **{"simulation.weeks": 8, "labels.pca_delay_weeks": 3}))
    assert seen
    for week, a, age in seen:
        assert a != 0
        assert age == (3 if a == 1 else 0)
        assert week - age >= 0


@pytest.mark.parametrize("name", ["bandit", "dqn", "ppo"])
def test_learning_agents_run_and_are_deterministic(cfg_factory, name):
    if name != "bandit":
        pytest.importorskip("torch")
    over = {"simulation.weeks": 6, "simulation.declarations_per_week": 400}
    w1, s1, a1 = simulate(cfg_factory("S1", name, **over, **{"scenario.change_weeks": [3]}))
    w2, _, _ = simulate(cfg_factory("S1", name, **over, **{"scenario.change_weeks": [3]}))
    assert w1.equals(w2)
    assert w1["n_forced"].sum() == 0
    assert np.isfinite(w1[["lambda_doc", "lambda_vis", "lambda_pca"]].to_numpy()).all()
    log = a1["log"].to_frame()
    assert {"agent", "random"} >= set(log.loc[log["origin"] != "rule_red", "origin"])


def test_random_controls_are_logged(cfg_factory):
    over = {"simulation.weeks": 10, "agent.params": {"adaptation": {"epsilon": 0.5}}}
    weekly, summary, arrays = simulate(cfg_factory("S0", "bandit", **over))
    log = arrays["log"].to_frame()
    assert summary["random_controls"] == int((log["origin"] == "random").sum()) > 0
    assert (log.loc[log["origin"] == "random", "action"] != 0).all()


@pytest.mark.parametrize("variant", ["xgboost_dual", "xgboost_dual_context", "bandit_fair"])
def test_fair_comparison_agents(cfg_factory, variant):
    """v2.1 variants run, keep their own results folder and log prices."""
    from crtsim.experiments.runner import run_dir_for
    cfg = cfg_factory("S1", variant, **{"simulation.weeks": 8, "scenario.change_weeks": [4]})
    assert run_dir_for(cfg).parent.parent.name == f"{cfg.agent.name}~{cfg.agent.label}"
    weekly, _, _ = simulate(cfg)
    assert weekly["n_forced"].sum() == 0
    assert np.isfinite(weekly["lambda_doc"]).all()
    assert weekly["n_random"].sum() == 0              # same inspection budget: no random controls


def test_direct_cost_of_random_controls_is_logged(cfg_factory):
    over = {"simulation.weeks": 10, "agent.params.adaptation.epsilon": 0.3,
            "agent.params.adaptation.alarm": False}
    weekly, summary, _ = simulate(cfg_factory("S0", "bandit", **over))
    assert summary["random_controls"] > 0
    assert np.isfinite(summary["random_cost_per_control"])
    assert (weekly.loc[weekly["n_random"] == 0, "random_cost"] == 0).all()


def test_nested_agent_override(cfg_factory):
    cfg = cfg_factory("S0", "bandit", **{"agent.params.adaptation.epsilon": 0.07})
    assert cfg.agent.params["adaptation"]["epsilon"] == 0.07
    assert cfg.agent.params["adaptation"]["memory"] is True          # rest of the yaml kept
