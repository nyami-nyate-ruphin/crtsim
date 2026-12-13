"""World: parameters, variation budget (eq. 9) and common random numbers."""

import numpy as np

from crtsim.seeding import make_streams
from crtsim.world import World
from crtsim.world.fraud_exogenous import variation_budget


def test_variation_budget_by_hand():
    # Two types, one rupture at week 2.
    p = np.array([[0.10, 0.02], [0.10, 0.02], [0.04, 0.08], [0.04, 0.08]])
    mu = np.array([[1.0, 2.0]] * 4)
    q = np.array([[0.5, 0.5], [0.5, 0.5], [0.4, 0.6], [0.4, 0.6]])
    d_r, d_p, d_t = variation_budget(p, mu, q)
    # reward p*mu: [0.10, 0.04] -> [0.04, 0.16]: max change 0.12
    assert np.isclose(d_r, 0.12)
    assert np.isclose(d_p, 0.10)
    assert np.isclose(d_t, 0.22)


def test_stationary_has_zero_variation(cfg_factory):
    world = World(cfg_factory("S0"), make_streams(5))
    assert world.variation_budget() == (0.0, 0.0, 0.0)
    assert world.change_weeks == []


def test_abrupt_changes_once(cfg_factory):
    cfg = cfg_factory("S1", **{"scenario.change_weeks": [12]})
    world = World(cfg, make_streams(5))
    traj = world.trajectories()
    changed = np.where(np.abs(np.diff(traj["p"], axis=0)).max(axis=1) > 0)[0] + 1
    assert list(changed) == [12]
    assert world.change_weeks == [12]
    assert world.variation_budget()[2] > 0


def test_parameters_are_valid(cfg_factory):
    for scenario in ("S0", "S1", "S2", "S3", "S4"):
        cfg = cfg_factory(scenario, **{"simulation.weeks": 104})
        traj = World(cfg, make_streams(2)).trajectories()
        assert np.all(traj["q"] >= cfg.world.q_min - 1e-12)
        assert np.allclose(traj["q"].sum(axis=1), 1.0)
        assert np.allclose(traj["phi"].sum(axis=1), 1.0)
        assert np.all((traj["p"] >= 0) & (traj["p"] <= 1))
        # F is kept unless p is truncated at 1, eq. (10).
        fraud = (traj["q"] * traj["p"]).sum(axis=1)
        assert np.all(fraud <= cfg.world.fraud_rate + 1e-12)


def test_common_random_numbers(cfg_factory):
    """Batches do not depend on how much the agent stream is used."""
    cfg = cfg_factory("S2")
    s1, s2 = make_streams(11), make_streams(11)
    s2["agent"].random(12345)     # a hungry agent
    w1, w2 = World(cfg, s1), World(cfg, s2)
    for week in range(5):
        b1, b2 = w1.week_batch(week), w2.week_batch(week)
        for name in ("types", "importers", "brokers", "regimes", "fraud", "u_detect", "u_recover"):
            assert np.array_equal(getattr(b1, name), getattr(b2, name)), name
        assert np.array_equal(b1.recovered, b2.recovered)
        assert np.array_equal(b1.features, b2.features)


def test_channel_shares(cfg_factory):
    """Simulated SYDONIA channel: red by rule -> red, green by rule -> green,
    configured shares among discretionary declarations."""
    cfg = cfg_factory()
    batch = World(cfg, make_streams(0)).week_batch(0)
    channel = batch.features[:, batch.feature_names.index("channel")].astype(int)
    assert np.all(channel[batch.regimes == 1] == 0)
    assert np.all(channel[batch.regimes == 0] == 3)
    disc = batch.regimes == 2
    shares = np.bincount(channel[disc], minlength=4) / disc.sum()
    assert np.allclose(shares, cfg.features.channel_shares, atol=1 / disc.sum() + 1e-9)


def test_ruptures_keep_fraud_concentration(cfg_factory):
    """Eq. (S2): a rupture exchanges fraud shares; it never flattens them."""
    for scenario in ("S1", "S2", "S4"):
        cfg = cfg_factory(scenario, **{"simulation.weeks": 104, "scenario.delta_q": 0.5})
        traj = World(cfg, make_streams(4)).trajectories()
        for key in ("phi", "q"):
            ref = np.sort(traj[key][0])
            assert all(np.allclose(np.sort(row), ref) for row in traj[key]), (scenario, key)


def test_partial_derangement():
    from crtsim.world.fraud_exogenous import partial_derangement

    rng = np.random.default_rng(0)
    assert np.array_equal(partial_derangement(8, 0.0, rng), np.arange(8))
    for delta, moved in ((0.1, 2), (0.5, 4), (1.0, 8)):
        perm = partial_derangement(8, delta, rng)
        assert sorted(perm) == list(range(8))
        assert (perm != np.arange(8)).sum() == moved


def test_batch_shares_follow_configuration(cfg_factory):
    """Regimes, fraud and simulated SYDONIA channels near their configured shares."""
    cfg = cfg_factory("S0", **{"simulation.declarations_per_week": 2000})
    world = World(cfg, make_streams(3))
    world.initial_history()
    batches = [world.week_batch(w) for w in range(10)]
    regimes = np.concatenate([b.regimes for b in batches])
    fraud = np.concatenate([b.fraud for b in batches])
    assert abs((regimes == 0).mean() - cfg.rules.green_share) < 0.05
    assert abs((regimes == 1).mean() - cfg.rules.red_share) < 0.02
    assert abs(fraud.mean() - cfg.world.fraud_rate) < 0.015


def test_psi_is_zero_for_fugitives(cfg_factory):
    world = World(cfg_factory("S0"), make_streams(4))
    world.initial_history()
    for w in range(6):
        b = world.week_batch(w)
        assert np.all(b.psi[b.importer_types == 2] == 0)
        assert np.all(b.psi[b.importer_types != 2] > 0)
