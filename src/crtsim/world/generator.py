"""Synthetic IM4 declarations (spec v2.0, section 5.1).

Each goods type has its own law over HS groups and attributes. HS groups are
fictitious (HS_01..HS_20). Some groups are green or red by rule (configs/rules);
each goods type sends a share of its declarations to those groups, drawn
around the configured shares. All modalities are fictitious and will be
calibrated on aggregated DGDA statistics after ethics clearance.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import FeatureConfig, RulesConfig
from crtsim.interfaces import REGIME_DISCRETIONARY, REGIME_GREEN, REGIME_RED, WeekParams

FEATURE_NAMES = ("hs_group", "origin", "office", "transport_mode", "log_value",
                 "operator_seniority", "channel")
CHANNEL_NAMES = ("red", "yellow", "blue", "green")   # simulated SYDONIA channel, by decreasing risk


def sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cum = probs.cumsum(axis=1)
    u = rng.random(probs.shape[0])[:, None]
    return np.minimum((u > cum).sum(axis=1), probs.shape[1] - 1)


class DeclarationGenerator:
    def __init__(self, cfg: FeatureConfig, rules: RulesConfig, n_types: int,
                 rng_design: np.random.Generator) -> None:
        self.cfg, self.rules, self.n_types = cfg, rules, n_types
        r = rng_design
        self.green = np.asarray(rules.green_groups, dtype=np.int64)
        self.red = np.asarray(rules.red_groups, dtype=np.int64)
        self.discretionary = np.setdiff1d(np.arange(cfg.n_hs_groups),
                                          np.concatenate([self.green, self.red]))
        k = rules.share_spread

        def around(share):
            if share <= 0:
                return np.zeros(n_types)
            return r.beta(share * k, (1 - share) * k, n_types)

        self.green_share = around(rules.green_share)
        self.red_share = around(rules.red_share)
        self.disc_probs = r.dirichlet(np.full(len(self.discretionary), 0.3), size=n_types)
        self.origin_probs = r.dirichlet(np.full(cfg.n_origins, 0.5), size=n_types)
        self.office_probs = r.dirichlet(np.ones(cfg.n_offices), size=n_types)
        self.mode_probs = r.dirichlet(np.ones(cfg.n_modes), size=n_types)
        self.logvalue_mean = r.normal(9.0, 1.0, n_types)
        self.logvalue_sd = r.uniform(0.5, 1.2, n_types)

        regime = np.full(cfg.n_hs_groups, REGIME_DISCRETIONARY, dtype=np.int64)
        regime[self.green] = REGIME_GREEN
        regime[self.red] = REGIME_RED
        self.regime_of_group = regime

    def sample_types(self, params: WeekParams, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.n_types, size=n, p=params.q)

    def sample_hs_groups(self, types: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = types.shape[0]
        u = rng.random(n)
        g_share, r_share = self.green_share[types], self.red_share[types]
        out = np.empty(n, dtype=np.int64)
        is_green = u < g_share
        is_red = (~is_green) & (u < g_share + r_share)
        is_disc = ~(is_green | is_red)
        pick = rng.random(n)
        if len(self.green):
            out[is_green] = self.green[(pick[is_green] * len(self.green)).astype(np.int64)]
        if len(self.red):
            out[is_red] = self.red[(pick[is_red] * len(self.red)).astype(np.int64)]
        idx = sample_categorical(self.disc_probs[types[is_disc]], rng)
        out[is_disc] = self.discretionary[idx]
        return out

    def regimes(self, hs_groups: np.ndarray) -> np.ndarray:
        return self.regime_of_group[hs_groups]

    def sample_features(self, types, hs_groups, regimes, seniority, risk_score,
                        rng: np.random.Generator) -> np.ndarray:
        """Observable attributes; the last column is the simulated SYDONIA channel."""
        origin = sample_categorical(self.origin_probs[types], rng)
        office = sample_categorical(self.office_probs[types], rng)
        mode = sample_categorical(self.mode_probs[types], rng)
        log_value = rng.normal(self.logvalue_mean[types], self.logvalue_sd[types])
        channel = self._channel(regimes, risk_score, rng)
        return np.column_stack([hs_groups, origin, office, mode, log_value,
                                seniority, channel]).astype(float)

    def _channel(self, regimes, risk_score, rng) -> np.ndarray:
        """Current selectivity: rules first, then thresholds on a noisy risk score."""
        n = regimes.shape[0]
        channel = np.full(n, 3, dtype=np.int64)              # green
        channel[regimes == REGIME_RED] = 0                   # red by rule
        disc = np.flatnonzero(regimes == REGIME_DISCRETIONARY)
        score = np.log(risk_score[disc] + 1e-6) + self.cfg.channel_noise * rng.standard_normal(disc.size)
        order = disc[np.argsort(-score, kind="stable")]
        bounds = np.round(np.cumsum(self.cfg.channel_shares) * disc.size).astype(int)
        start = 0
        for idx, stop in enumerate(bounds):
            channel[order[start:stop]] = idx
            start = stop
        channel[order[start:]] = 3
        return channel
