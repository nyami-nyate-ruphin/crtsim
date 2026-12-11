"""Oracle policy: fractional knapsack on expected gains, eqs. (15) and (S4).

The oracle knows q_w, p_w and mu_w. It inspects profiles by decreasing
expected gain g_w(c) = p_w(c) mu_w(c) - kappa until the capacity is used,
and never inspects a profile with g_w(c) <= 0. With unit weights the greedy
order is optimal.
"""

from __future__ import annotations

import numpy as np

from crtsim.interfaces import WeekParams


def expected_gain(params: WeekParams, kappa: float) -> np.ndarray:
    """g_w(c) = p_w(c) mu_w(c) - kappa, the expected reward of an inspection, eq. (7)."""
    return params.p * params.mu - kappa


def knapsack_rates(q: np.ndarray, gain: np.ndarray, capacity: float) -> np.ndarray:
    """Optimal inspection rate rho*(c) for each profile, eq. (S4).

    `capacity` is the share of the flow that can be inspected (beta, or
    K_w / N_w for the effective weekly capacity).
    """
    q = np.asarray(q, dtype=float)
    gain = np.asarray(gain, dtype=float)
    rho = np.zeros_like(q)
    remaining = float(capacity)
    for c in np.argsort(-gain, kind="stable"):
        if gain[c] <= 0 or remaining <= 1e-15:
            break
        take = min(1.0, remaining / q[c])
        rho[c] = take
        remaining -= take * q[c]
    return rho


def oracle_rate(params: WeekParams, kappa: float, capacity: float) -> tuple[float, np.ndarray]:
    """J*_w per declaration and the rates rho*_w, eq. (15)."""
    gain = expected_gain(params, kappa)
    rho = knapsack_rates(params.q, gain, capacity)
    return float(np.sum(params.q * rho * gain)), rho


def clairvoyant_value(counts: np.ndarray, gain: np.ndarray, capacity: int) -> float:
    """Diagnostic oracle that knows the realised counts n_w(c) of the week.

    It inspects up to `capacity` declarations, best expected gain first.
    """
    remaining = int(capacity)
    value = 0.0
    for c in np.argsort(-gain, kind="stable"):
        if gain[c] <= 0 or remaining <= 0:
            break
        m = min(int(counts[c]), remaining)
        value += m * gain[c]
        remaining -= m
    return float(value)
