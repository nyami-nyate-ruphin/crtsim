"""Weekly LP oracle, eq. (18), checked against brute force; v0 knapsack helpers."""

import itertools

import numpy as np
from scipy.optimize import linprog

from crtsim.evaluation.oracle import clairvoyant_value, knapsack_rates, weekly_lp
from crtsim.interfaces import USAGE


def brute_force(gains, legal, capacities):
    best, m = -np.inf, gains.shape[0]
    for assign in itertools.product(range(4), repeat=m):
        if not all(legal[i, a] for i, a in enumerate(assign)):
            continue
        if np.any(USAGE[list(assign)].sum(axis=0) > capacities):
            continue
        best = max(best, float(sum(gains[i, a] for i, a in enumerate(assign))))
    return best


def test_lp_matches_brute_force_and_is_integral():
    """Capacities are nested (visit inside documentary) and PCA is separate:
    the constraint matrix is a flow network, so the LP optimum is integral."""
    rng = np.random.default_rng(0)
    for _ in range(150):
        m = int(rng.integers(1, 7))
        gains = rng.normal(0.0, 1.0, (m, 4))
        gains[:, V_] = 0.0
        legal = rng.random((m, 4)) < 0.8
        legal[:, 0] = True
        caps = rng.integers(0, 4, 3)
        caps[1] = min(caps[1], caps[0])
        value, x = weekly_lp(gains, legal, caps)
        assert np.isclose(value, brute_force(gains, legal, caps), atol=1e-9)
        assert np.allclose(x, np.round(x), atol=1e-9)
        assert np.all(x[~legal] < 1e-9)


V_ = 0


def test_lp_handles_empty_week():
    value, x = weekly_lp(np.zeros((0, 4)), np.zeros((0, 4), dtype=bool), [1, 1, 1])
    assert value == 0.0 and x.shape == (0, 4)


def lp_value(q, gain, capacity):
    res = linprog(-(q * gain), A_ub=[q], b_ub=[capacity], bounds=[(0, 1)] * len(q), method="highs")
    return -res.fun


def test_knapsack_matches_linear_programme():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = rng.integers(2, 7)
        q = rng.dirichlet(np.ones(c))
        gain = rng.normal(0.02, 0.05, c)
        capacity = rng.uniform(0.0, 1.0)
        rho = knapsack_rates(q, gain, capacity)
        assert np.all((rho >= 0) & (rho <= 1))
        assert np.sum(q * rho) <= capacity + 1e-12
        assert np.isclose(np.sum(q * rho * gain), lp_value(q, gain, capacity), atol=1e-9)


def test_clairvoyant_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(100):
        c = rng.integers(2, 5)
        counts = rng.integers(0, 4, c)
        gain = rng.normal(0.0, 0.1, c)
        capacity = int(rng.integers(0, 6))
        best = 0.0
        for m in itertools.product(*(range(n + 1) for n in counts)):
            if sum(m) <= capacity:
                best = max(best, float(np.dot(m, gain)))
        assert np.isclose(clairvoyant_value(counts, gain, capacity), best)
