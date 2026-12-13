"""Customs environment v1: order of operations, masks, delays, no leakage (spec v2.0, 6 and 9)."""

import numpy as np

from crtsim.env.factory import build_environment
from crtsim.interfaces import B, J, R, REGIME_GREEN, REGIME_RED, USAGE, V, Observation
from crtsim.world.outcomes import detection_tables


def play(env, world, weeks, choose):
    """Run `weeks` weeks with `choose(obs) -> action`; return feedbacks and records."""
    out = []
    for w in range(weeks):
        obs = env.begin_week(world.week_batch(w))
        while obs is not None:
            obs = env.step(choose(obs))
        out.append(env.end_week())
    return out


def test_week_respects_rules_and_capacities(cfg_factory):
    cfg = cfg_factory("S0")
    world, env = build_environment(cfg)
    for fb, rec in play(env, world, 6, lambda obs: R):
        b = rec.batch
        red = b.regimes == REGIME_RED
        assert np.all(rec.actions[red] == R) and np.all(rec.by_rule == red)
        green_ordinary = (b.regimes == REGIME_GREEN) & ~rec.presumed_fugitive
        assert not np.any(np.isin(rec.actions[green_ordinary], (J, R)))
        agent = ~red
        used = USAGE[rec.actions[agent]].sum(axis=0)
        assert np.all(used <= np.asarray(rec.capacities_agent))
        # an agent asking R for everything is forced to V once capacity is gone
        assert rec.forced.sum() > 0
        assert np.all(rec.actions[rec.forced] == V)
        assert len(fb.observations) == agent.sum() == len(fb.actions)


def test_blue_results_come_back_after_exactly_delta_weeks(cfg_factory):
    delay = 3
    cfg = cfg_factory("S0", **{"labels.pca_delay_weeks": delay})
    world, env = build_environment(cfg)

    def choose(obs):
        return B if obs.action_mask[B] else V

    results = play(env, world, 8, choose)
    for w, (fb, rec) in enumerate(results):
        blue = [r for r in fb.revealed if r.channel == B]
        if w < delay:
            assert blue == []
        else:
            n_blue_then = int(((results[w - delay][1].actions == B)).sum())
            assert len(blue) == n_blue_then > 0
            assert all(r.decision_week == w - delay for r in blue)
        # red by rule results are known the same week
        assert sum(r.by_rule for r in fb.revealed) == int(rec.by_rule.sum())


def test_agent_never_sees_hidden_truth(cfg_factory):
    """Observations carry only customs-side fields; results only once revealed."""
    assert set(Observation._fields) == {"profile", "importer_class", "broker_class", "regime",
                                        "budget_levels", "action_mask", "features"}
    cfg = cfg_factory("S0", **{"labels.pca_delay_weeks": 4})
    world, env = build_environment(cfg)
    rng = np.random.default_rng(0)

    def choose(obs):
        legal = np.flatnonzero(obs.action_mask)
        return int(rng.choice(legal))

    for w, (fb, rec) in enumerate(play(env, world, 6, choose)):
        assert all(r.decision_week <= w for r in fb.revealed)
        assert all(r.channel != V for r in fb.revealed)
        assert all(r.decision_week + 4 == w for r in fb.revealed if r.channel == B)
        names = rec.batch.feature_names
        assert not {"fraud", "collusion", "importer_type", "fraud_type"} & set(names)


def test_no_post_clearance_recovery_from_fugitives(cfg_factory):
    cfg = cfg_factory("S0", **{"operators.new_shares": [0.0, 0.0, 1.0],
                               "operators.new_per_week": 80.0})
    world, env = build_environment(cfg)
    found = 0
    for w in range(10):
        b = world.week_batch(w)
        for i in np.flatnonzero(b.fraud & (b.importer_types == 2)):
            detected, recovered, _ = world.outcomes.realise(b, int(i), B)
            found += detected
            assert recovered == 0.0
    assert found > 0


def test_detection_is_coupled_across_channels(cfg_factory):
    """One uniform per declaration (CRN): a channel with higher detection
    probability detects every fraud that a lower one detects."""
    cfg = cfg_factory("S0")
    world, _ = build_environment(cfg)
    d = detection_tables(cfg.channels)
    checked = 0
    for w in range(5):
        b = world.week_batch(w)
        for i in np.flatnonzero(b.fraud):
            z, th = int(b.collusion[i]), int(b.fraud_type[i])
            det = {a: world.outcomes.realise(b, int(i), a)[0] for a in (B, J, R)}
            for a1 in (B, J, R):
                for a2 in (B, J, R):
                    if d[z, a1, th] >= d[z, a2, th] and det[a2]:
                        assert det[a1]
                        checked += 1
    assert checked > 0
