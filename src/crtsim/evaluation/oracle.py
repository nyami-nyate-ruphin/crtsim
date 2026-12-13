"""Oracle policies.

v1 oracle, eq. (18): each week, a linear programme assigns the agent's
declarations to channels with their true expected gains, under the three
capacities left after mandatory reds and the legal masks. It knows the week's
batch (clairvoyant); in expectation this equals the proportion form of eq. (18).
The fugitive reserve does not bind the oracle: the regret it causes is
measured separately (experiment E5).

The v0 knapsack helpers are kept: they solve the single-capacity case.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from crtsim.interfaces import USAGE, WeekParams


def weekly_lp(gains: np.ndarray, legal: np.ndarray, capacities) -> tuple[float, np.ndarray]:
    """Maximise sum g_ia x_ia s.t. sum_a x_ia = 1, x_ia <= legal_ia, sum_i u_k(a) x_ia <= K_k."""
    m = gains.shape[0]
    if m == 0:
        return 0.0, np.zeros((0, 4))
    c = -gains.reshape(-1)
    rows = np.repeat(np.arange(m), 4)
    cols = np.arange(4 * m)
    a_eq = sparse.csr_matrix((np.ones(4 * m), (rows, cols)), shape=(m, 4 * m))
    ub_rows, ub_cols, ub_vals = [], [], []
    for k in range(3):
        for a in range(4):
            if USAGE[a, k]:
                idx = np.arange(m) * 4 + a
                ub_rows.append(np.full(m, k))
                ub_cols.append(idx)
                ub_vals.append(np.ones(m))
    a_ub = sparse.csr_matrix((np.concatenate(ub_vals), (np.concatenate(ub_rows), np.concatenate(ub_cols))),
                             shape=(3, 4 * m))
    upper = legal.reshape(-1).astype(float)
    res = linprog(c, A_ub=a_ub, b_ub=np.asarray(capacities, dtype=float), A_eq=a_eq,
                  b_eq=np.ones(m), bounds=np.column_stack([np.zeros(4 * m), upper]),
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"oracle LP failed: {res.message}")
    x = res.x.reshape(m, 4)
    return float(gains.reshape(-1) @ res.x), x


# ---- v0 helpers (single capacity) ----------------------------------------- #
def expected_gain(params: WeekParams, kappa: float) -> np.ndarray:
    return params.p * params.mu - kappa


def knapsack_rates(q: np.ndarray, gain: np.ndarray, capacity: float) -> np.ndarray:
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


def clairvoyant_value(counts: np.ndarray, gain: np.ndarray, capacity: int) -> float:
    remaining = int(capacity)
    value = 0.0
    for c in np.argsort(-gain, kind="stable"):
        if gain[c] <= 0 or remaining <= 0:
            break
        m = min(int(counts[c]), remaining)
        value += m * gain[c]
        remaining -= m
    return float(value)
