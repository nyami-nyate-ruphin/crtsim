"""Oracle, eq. (15)/(S4): checked against a linear programme and brute force."""

import itertools

import numpy as np
from scipy.optimize import linprog

from crtsim.evaluation.oracle import clairvoyant_value, knapsack_rates, oracle_rate
from crtsim.interfaces import WeekParams


def lp_value(q, gain, capacity):
    """max sum q rho gain  s.t.  sum q rho <= capacity, 0 <= rho <= 1."""
    res = linprog(-(q * gain), A_ub=[q], b_ub=[capacity], bounds=[(0, 1)] * len(q), method="highs")
    return -res.fun


def test_knapsack_matches_linear_programme():
    rng = np.random.default_rng(0)
    for _ in range(300):
        c = rng.integers(2, 7)
        q = rng.dirichlet(np.ones(c))
        gain = rng.normal(0.02, 0.05, c)
        capacity = rng.uniform(0.0, 1.0)
        rho = knapsack_rates(q, gain, capacity)
        assert np.all((rho >= 0) & (rho <= 1))
        assert np.sum(q * rho) <= capacity + 1e-12
        assert np.isclose(np.sum(q * rho * gain), lp_value(q, gain, capacity), atol=1e-9)


def test_unprofitable_profiles_are_never_inspected():
    q = np.array([0.5, 0.5])
    rho = knapsack_rates(q, np.array([-0.01, 0.0]), capacity=1.0)
    assert np.all(rho == 0)


def test_oracle_rate_uses_expected_gain():
    params = WeekParams(q=np.array([0.5, 0.5]), p=np.array([0.2, 0.01]), mu=np.array([1.0, 1.0]))
    j_star, rho = oracle_rate(params, kappa=0.02, capacity=0.1)
    # Only profile 0 is profitable (gain 0.18); capacity 0.1 -> rho = 0.2.
    assert np.allclose(rho, [0.2, 0.0])
    assert np.isclose(j_star, 0.5 * 0.2 * 0.18)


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
