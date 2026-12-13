"""Hidden outcomes and expected gains (spec v2.0, sections 5.3-5.4).

For declaration i of goods type c, hidden importer type u and broker g:

    collusion_i = 1[U'_i < pi(g)]
    p_i         = min(1, k * p_w(c) * m(u) * (M if collusion_i else 1))      (S1)
    y_i         = 1[U_i < p_i],  theta_i ~ Cat(vartheta_c),  R_i = y_i mu(c) G_i

A control by channel a detects the fraud iff V_i < d(a, theta_i, zeta_i)
(S2), and a blue control recovers the amount iff W_i < psi(u). All uniforms
are drawn once, on arrival, from the "outcomes" stream: two agents that send
the same declaration to the same channel get exactly the same result.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import ChannelsConfig, OperatorsConfig


def detection_tables(ch: ChannelsConfig) -> np.ndarray:
    """d[zeta, a, theta]; zeta 0 = importer alone, 1 = collusion; a in V, B, J, R."""
    d = np.zeros((2, 4, 4))
    for zeta, table in ((0, ch.detection_importer_only), (1, ch.detection_collusion)):
        for a, key in ((1, "B"), (2, "J"), (3, "R")):
            d[zeta, a] = table[key]
    return d


class OutcomeModel:
    def __init__(self, ops: OperatorsConfig, ch: ChannelsConfig, theta_probs: np.ndarray,
                 norm: float, reward: str, sigma_r: float) -> None:
        self.ops, self.ch = ops, ch
        self.sigma_r = sigma_r
        self.theta_probs = theta_probs              # (C, 4)
        self.norm = norm                            # k in (S1), keeps the overall rate near F
        self.reward = reward
        self.d = detection_tables(ch)
        self.risk = np.asarray(ops.risk)
        self.psi_by_type = np.asarray(ops.recovery)
        self.cost = np.asarray(ch.kappa) + ch.omega * np.asarray(ch.tau_days)

    def fraud_probabilities(self, base_p, types, importer_types, collusion_prob):
        """Return (p if the broker colludes, p if not) for each declaration."""
        p0 = self.norm * base_p[types] * self.risk[importer_types]
        p_alone = np.minimum(1.0, p0)
        p_coll = np.minimum(1.0, p0 * self.ops.complicity_multiplier)
        return p_coll, p_alone

    def draw(self, base_p, mu, types, importer_types, collusion_prob, rng):
        n = types.shape[0]
        u_fraud, u_coll, u_theta = rng.random(n), rng.random(n), rng.random(n)
        u_detect, u_recover = rng.random(n), rng.random(n)
        sigma = self.sigma_r
        mult = rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=n)

        p_coll, p_alone = self.fraud_probabilities(base_p, types, importer_types, collusion_prob)
        collusion = u_coll < collusion_prob
        p = np.where(collusion, p_coll, p_alone)
        fraud = u_fraud < p
        cum = self.theta_probs[types].cumsum(axis=1)
        theta = np.minimum((u_theta[:, None] > cum).sum(axis=1), 3)
        if self.reward == "count":
            amount = fraud.astype(float)
        else:
            amount = np.where(fraud, mu[types] * mult, 0.0)
        psi = self.psi_by_type[importer_types]

        # Expected reward of each channel, eq. (12), from the true probabilities.
        mu_eff = np.ones_like(mu) if self.reward == "count" else mu
        gains = np.zeros((n, 4))
        th = self.theta_probs[types]                                  # (n, 4)
        for a in (1, 2, 3):
            det_coll = th @ self.d[1, a]                               # (n,)
            det_alone = th @ self.d[0, a]
            expected = collusion_prob * p_coll * det_coll + (1 - collusion_prob) * p_alone * det_alone
            psi_a = psi if a == 1 else 1.0
            gains[:, a] = mu_eff[types] * psi_a * expected - self.cost[a]
        return {
            "collusion": collusion, "fraud": fraud, "fraud_type": theta, "recovered": amount,
            "u_detect": u_detect, "u_recover": u_recover, "psi": psi, "gains": gains,
            "risk_score": collusion_prob * p_coll + (1 - collusion_prob) * p_alone,
        }

    def realise(self, batch, i: int, a: int) -> tuple[bool, float, float]:
        """(detected, amount recovered, realised reward) of channel a on declaration i."""
        if a == 0:
            return False, 0.0, 0.0
        detected = bool(batch.fraud[i]) and batch.u_detect[i] < self.d[int(batch.collusion[i]), a,
                                                                       int(batch.fraud_type[i])]
        recovered = 0.0
        if detected:
            recovered = float(batch.recovered[i])
            if a == 1 and not batch.u_recover[i] < batch.psi[i]:
                recovered = 0.0
        return detected, recovered, recovered - float(self.cost[a])
