"""Contextual bandit of the proposal (spec v2.0, section 8, v2).

A linear upper-confidence bandit (LinUCB) per control channel on the state
variables of eq. (8) (profile, importer class, broker class, regime), the
channel SYDONIA proposes (an observed attribute of the declaration), and the
profile x importer-class interaction. For each channel a in {B, J, R} it
estimates the amount recovered, E[R | s, a]; the green channel is worth 0.
The score of a channel is its estimate plus an uncertainty bonus, minus its
cost; `Adaptation` subtracts the resource prices (eq. 17), adds the random
controls (eq. 22) and runs the drift alarm (eq. 21).

Learning is delayed as in reality: yellow and red results at week end, blue
results `pca_delay_weeks` later. Each result is weighted by gamma^(age), and
the statistics decay by gamma every week (eq. 20).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.agents.adaptation import CONTROLS, Adaptation, AdaptationConfig
from crtsim.interfaces import AgentContext, Feedback, Observation


def state_key(obs: Observation) -> tuple:
    """Discrete context: profile, importer class, broker class, regime and the
    channel SYDONIA proposes (last observed attribute, 0 red ... 3 green)."""
    return (obs.profile, obs.importer_class, obs.broker_class, obs.regime, int(obs.features[-1]))


def state_features(obs: Observation, n_profiles: int) -> np.ndarray:
    """One-hot encoding of the context, profile x importer-class interaction
    and a constant."""
    p, e, z, g, ch = state_key(obs)
    P = n_profiles
    x = np.zeros(P + 4 + 3 + 3 + 4 + 4 * P + 4 * P + 12 + 1)
    x[p] = 1.0
    x[P + e] = 1.0
    x[P + 4 + z] = 1.0
    x[P + 7 + g] = 1.0
    x[P + 10 + ch] = 1.0
    x[P + 14 + 4 * p + e] = 1.0
    x[5 * P + 14 + 4 * p + ch] = 1.0
    x[9 * P + 14 + 3 * e + z] = 1.0
    x[-1] = 1.0
    return x


class LinUCBAgent:
    name = "bandit"

    def __init__(self, alpha: float = 0.05, ridge: float = 1.0, target: str = "irregular",
                 sampling: str = "thompson", adaptation: Optional[dict] = None) -> None:
        if target not in ("irregular", "amount"):
            raise ValueError(f"Unknown target: {target}")
        if sampling not in ("thompson", "ucb"):
            raise ValueError(f"Unknown sampling: {sampling}")
        self.alpha, self.ridge, self.target, self.sampling = float(alpha), float(ridge), target, sampling
        self.adapt_cfg = AdaptationConfig(**(adaptation or {}))

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        self.ctx, self.rng = ctx, rng
        self.adapt = Adaptation(self.adapt_cfg, ctx, rng)
        self.d = len(state_features(_dummy_obs(), ctx.n_profiles))
        eye = np.eye(self.d)
        self.A = {a: self.ridge * eye.copy() for a in CONTROLS}
        self.b = {a: np.zeros(self.d) for a in CONTROLS}
        # amount recovered when an irregularity is found, per (profile, channel,
        # presumed fugitive): the linear model then only learns the hit rate
        P = ctx.n_profiles
        self.m_num, self.m_den = np.zeros((P, 4, 2)), np.zeros((P, 4, 2))
        self._refresh()

    def _refresh(self) -> None:
        self.A_inv = {a: np.linalg.inv(self.A[a]) for a in CONTROLS}
        self.theta = {a: self.A_inv[a] @ self.b[a] for a in CONTROLS}
        self._cache: dict[tuple, np.ndarray] = {}

    def _moments(self, obs: Observation) -> tuple:
        """Per channel: estimate, its standard error, amount if irregular."""
        key = state_key(obs)
        out = self._cache.get(key)
        if out is None:
            x = state_features(obs, self.ctx.n_profiles)
            f = int(obs.importer_class == 0)
            mean, sd, amount = np.zeros(4), np.zeros(4), np.ones(4)
            for a in CONTROLS:
                mean[a] = float(self.theta[a] @ x)
                sd[a] = float(np.sqrt(x @ self.A_inv[a] @ x))
                if self.target == "irregular":
                    num, den = self.m_num[obs.profile, a, f], self.m_den[obs.profile, a, f]
                    amount[a] = (num + 1.0) / (den + 1.0)       # prior: one unit amount
            out = (mean, sd, amount)
            self._cache[key] = out
        return out

    def scores(self, obs: Observation) -> np.ndarray:
        """Expected reward per channel: Thompson draw (default) or upper bound."""
        mean, sd, amount = self._moments(obs)
        if self.sampling == "thompson":
            est = mean + self.alpha * sd * self.rng.standard_normal(4)
        else:
            est = mean + self.alpha * sd
        if self.target == "irregular":
            est = np.maximum(est, 0.0) * amount
        s = est - self.adapt.cost
        s[0] = 0.0
        return s

    def act(self, obs: Observation) -> int:
        return self.adapt.choose(obs, self.scores(obs))

    def end_of_week(self, feedback: Feedback) -> None:
        gamma = self.adapt.gamma()
        eye = np.eye(self.d)
        for a in CONTROLS:                                     # forget, eq. (20)
            self.A[a] = gamma * (self.A[a] - self.ridge * eye) + self.ridge * eye
            self.b[a] *= gamma
        self.m_num *= gamma
        self.m_den *= gamma
        for obs, a, reward, irregular, age, _expl in self.adapt.end_week(feedback):
            x = state_features(obs, self.ctx.n_profiles)
            w = gamma ** age
            amount = reward + self.adapt.cost[a]               # amount recovered
            target = float(irregular) if self.target == "irregular" else amount
            self.A[a] += w * np.outer(x, x)
            self.b[a] += w * target * x
            if irregular:
                f = int(obs.importer_class == 0)
                self.m_num[obs.profile, a, f] += w * amount
                self.m_den[obs.profile, a, f] += w
        self._refresh()
        self.adapt.update_prices(self.scores)

    # ------------------------------------------------------------------ #
    def policy_table(self) -> Optional[np.ndarray]:
        return np.vstack([self.theta[a] for a in CONTROLS])

    def estimates(self) -> Optional[np.ndarray]:
        return self.adapt.estimates_table()

    def alarms(self) -> list:
        return list(self.adapt.alarm_weeks)

    def prices(self) -> np.ndarray:
        return self.adapt.prices.value.copy()

    def explored_flags(self) -> np.ndarray:
        return np.asarray(self.adapt.week_explored, dtype=bool)

    def counterfactual_actions(self) -> np.ndarray:
        return np.asarray(self.adapt.week_counterfactual, dtype=np.int64)


def _dummy_obs() -> Observation:
    return Observation(0, 0, 0, 0, (0, 0, 0), (True,) * 4, np.zeros(1))  # last attribute: channel 0
