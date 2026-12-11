"""Exogenous non-stationary fraud: regimes and variation budget.

Formulation, section 4: (q_w, p_w, mu_w) stay constant between ruptures and
change at each of them. A rupture moves fraud between types at constant
global rate F. It exchanges the fraud shares of a random subset of
m = max(2, round(delta * C)) types, with no type keeping its own share:

    phi_after = Pi_delta phi_before                                  (S2)

Pi_delta permutes only those m types. The set of values of phi is kept, so
fraud stays as concentrated as before: repeated ruptures do not flatten it.
(A first version mixed phi with a permuted copy; after a few ruptures fraud
became almost uniform and targeting lost its object. See NOTES_v0.md.)

Then p_w(c) = min(1, F * phi_w(c) / q_w(c)), eq. (10) with eta = 0.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import ScenarioConfig, WorldConfig
from crtsim.interfaces import WeekParams


def floored_simplex(raw: np.ndarray, q_min: float) -> np.ndarray:
    """Map a probability vector to one whose entries are all >= q_min."""
    raw = np.asarray(raw, dtype=float)
    raw = raw / raw.sum()
    return q_min + (1.0 - q_min * raw.size) * raw


def partial_derangement(n: int, delta: float, rng: np.random.Generator) -> np.ndarray:
    """Permutation of {0..n-1} that moves m = max(2, round(delta * n)) elements.

    The m chosen elements are cycled, so none of them stays in place; the
    others are fixed. delta = 0 gives the identity.
    """
    perm = np.arange(n)
    if delta <= 0:
        return perm
    m = min(n, max(2, int(round(delta * n))))
    subset = rng.choice(n, size=m, replace=False)
    perm[subset] = np.roll(subset, 1)
    return perm


def variation_budget(p: np.ndarray, mu: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
    """Delta_R, Delta_P and Delta_T read on the parameters, eq. (9).

    Arrays have shape (W, C). Changes happen at week boundaries, so summing
    over weeks equals summing over decision steps.
    """
    reward = p * mu
    delta_r = float(np.abs(np.diff(reward, axis=0)).max(axis=1).sum()) if len(p) > 1 else 0.0
    delta_p = float(np.abs(np.diff(q, axis=0)).max(axis=1).sum()) if len(q) > 1 else 0.0
    return delta_r, delta_p, delta_r + delta_p


class ExogenousFraud:
    """Pre-computes the whole trajectory of (q_w, phi_w, p_w, mu_w)."""

    def __init__(
        self,
        world: WorldConfig,
        scenario: ScenarioConfig,
        weeks: int,
        rng_design: np.random.Generator,
        rng_regimes: np.random.Generator,
    ) -> None:
        self.world = world
        self.scenario = scenario
        self.weeks = weeks
        n = world.n_types

        q0 = floored_simplex(rng_design.dirichlet(np.full(n, world.alpha_q)), world.q_min)
        phi0 = rng_design.dirichlet(np.full(n, world.alpha_phi))
        mu = rng_design.uniform(world.mu_low, world.mu_high, n)
        mu = mu / mu.mean()

        self.q, self.phi, self.change_weeks = self._trajectories(q0, phi0, rng_regimes)
        self.p = np.minimum(1.0, world.fraud_rate * self.phi / self.q)
        self.mu = np.tile(mu, (weeks, 1))

    # ------------------------------------------------------------------ #
    def _displace(self, q, phi, rng):
        """One rupture, eq. (S2), applied to phi and (if delta_q > 0) to q."""
        sc = self.scenario
        new_phi = phi[partial_derangement(len(phi), sc.delta, rng)]
        new_q = q[partial_derangement(len(q), sc.delta_q, rng)]
        return new_q, new_phi

    def _trajectories(self, q0, phi0, rng):
        sc, W = self.scenario, self.weeks
        q = np.tile(q0, (W, 1))
        phi = np.tile(phi0, (W, 1))
        changes: list[int] = []

        if sc.kind == "stationary":
            pass

        elif sc.kind in ("abrupt", "periodic"):
            weeks = sc.change_weeks if sc.kind == "abrupt" else range(sc.period, W, sc.period)
            cur_q, cur_phi = q0, phi0
            for w in weeks:
                cur_q, cur_phi = self._displace(cur_q, cur_phi, rng)
                q[w:], phi[w:] = cur_q, cur_phi
                changes.append(int(w))

        elif sc.kind == "drift":
            cur_q, cur_phi = q0, phi0
            for start in sc.change_weeks:
                tgt_q, tgt_phi = self._displace(cur_q, cur_phi, rng)
                for j in range(sc.drift_length):
                    w = start + j
                    if w >= W:
                        break
                    frac = (j + 1) / sc.drift_length
                    q[w] = cur_q + frac * (tgt_q - cur_q)
                    phi[w] = cur_phi + frac * (tgt_phi - cur_phi)
                end = min(start + sc.drift_length, W)
                q[end:], phi[end:] = tgt_q, tgt_phi
                cur_q, cur_phi = tgt_q, tgt_phi
                changes.append(int(start))

        elif sc.kind == "recurrent":
            q_b, phi_b = self._displace(q0, phi0, rng)
            for w in range(W):
                if (w // sc.period) % 2 == 1:
                    q[w], phi[w] = q_b, phi_b
            changes = list(range(sc.period, W, sc.period))

        else:  # validated in config, kept for safety
            raise ValueError(f"Unknown scenario kind: {sc.kind}")

        return q, phi, changes

    # ------------------------------------------------------------------ #
    def params(self, week: int) -> WeekParams:
        return WeekParams(q=self.q[week].copy(), p=self.p[week].copy(), mu=self.mu[week].copy())

    def observe_inspections(self, week: int, rho: np.ndarray) -> None:
        """Exogenous fraud does not react to inspections (eta = 0)."""
        return None

    def variation_budget(self) -> tuple[float, float, float]:
        return variation_budget(self.p, self.mu, self.q)
