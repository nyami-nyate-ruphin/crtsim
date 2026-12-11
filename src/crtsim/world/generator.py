"""Synthetic ASYCUDA-like declarations (specification, section 5.1).

Each latent type k has its own law F_k over the attributes. All modalities
are fictitious (HS_01, ORIG_01, OFF_1, ...). After NASREC clearance, the
marginals can be calibrated on aggregated DGDA statistics through the
configuration, without changing this code.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import FeatureConfig
from crtsim.interfaces import WeekParams

CHANNELS = ("red", "yellow", "blue", "green")      # by decreasing risk
TRANSPORT_MODES = ("sea", "road", "air", "rail")


def sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row of `probs` (rows sum to 1), vectorised."""
    cum = probs.cumsum(axis=1)
    u = rng.random(probs.shape[0])[:, None]
    idx = (u > cum).sum(axis=1)
    return np.minimum(idx, probs.shape[1] - 1)


class DeclarationGenerator:
    def __init__(self, cfg: FeatureConfig, n_types: int, rng_design: np.random.Generator) -> None:
        self.cfg = cfg
        self.n_types = n_types
        r = rng_design
        self.hs_probs = r.dirichlet(np.full(cfg.n_hs_groups, 0.3), size=n_types)
        self.origin_probs = r.dirichlet(np.full(cfg.n_origins, 0.5), size=n_types)
        self.office_probs = r.dirichlet(np.ones(cfg.n_offices), size=n_types)
        self.mode_probs = r.dirichlet(np.ones(cfg.n_modes), size=n_types)
        self.logvalue_mean = r.normal(9.0, 1.0, n_types)
        self.logvalue_sd = r.uniform(0.5, 1.2, n_types)
        self.seniority_shape = r.uniform(1.0, 4.0, n_types)

    def sample_types(self, params: WeekParams, n: int, rng: np.random.Generator) -> np.ndarray:
        """k_i ~ Cat(q_w), eq. (S1). Arrival order is the draw order (random)."""
        return rng.choice(self.n_types, size=n, p=params.q)

    def sample_features(
        self, types: np.ndarray, params: WeekParams, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """x_i | k_i ~ F_k."""
        n = types.shape[0]
        return {
            "hs_group": sample_categorical(self.hs_probs[types], rng),
            "origin": sample_categorical(self.origin_probs[types], rng),
            "office": sample_categorical(self.office_probs[types], rng),
            "transport_mode": sample_categorical(self.mode_probs[types], rng),
            "log_value": rng.normal(self.logvalue_mean[types], self.logvalue_sd[types]),
            "operator_seniority": rng.gamma(self.seniority_shape[types], 2.0),
            "channel": self._channel(types, params, n, rng),
        }

    def _channel(self, types, params, n, rng) -> np.ndarray:
        """Simulated selectivity: thresholds on a noisy score correlated with p_w.

        The existing risk engine is informative but imperfect; the noise level
        is set by `channel_noise`. Channel shares are those of the config.
        """
        score = np.log(params.p[types] + 1e-6) + self.cfg.channel_noise * rng.standard_normal(n)
        order = np.argsort(-score, kind="stable")
        bounds = np.round(np.cumsum(self.cfg.channel_shares) * n).astype(int)
        channel = np.empty(n, dtype=np.int64)
        start = 0
        for idx, stop in enumerate(bounds):
            channel[order[start:stop]] = idx
            start = stop
        channel[order[start:]] = len(bounds) - 1
        return channel
