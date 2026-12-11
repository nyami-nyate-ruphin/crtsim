"""Reference policies needed by v0.

- RandomAgent: inspects each declaration with probability beta (a floor).
- InformedAgent: knows the oracle's target rates. Used only for tests.
- TableAgent: plays a fixed table pi(a = 1 | c, b). Used for tests now, and in
  v4 to replay extracted rules.

The other v1 references (channel rule, epsilon-greedy) and the bandits will be
added in v1. Agents import nothing from crtsim except `interfaces`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.interfaces import AgentContext, Feedback, Observation


class RandomAgent:
    name = "random"

    def __init__(self, ctx: AgentContext, rate: Optional[float] = None) -> None:
        self.ctx = ctx
        self.rate = ctx.beta if rate is None else float(rate)

    def reset(self, n_profiles: int, n_levels: int, rng: np.random.Generator) -> None:
        self.n_profiles, self.n_levels, self.rng = n_profiles, n_levels, rng

    def act(self, obs: Observation) -> int:
        if obs.budget_level == 0:
            return 0
        return int(self.rng.random() < self.rate)

    def end_of_week(self, feedback: Feedback) -> None:
        return None

    def policy_table(self) -> np.ndarray:
        table = np.full((self.n_profiles, self.n_levels), self.rate)
        table[:, 0] = 0.0
        return table

    def estimates(self) -> Optional[np.ndarray]:
        return None


class InformedAgent:
    """Plays the oracle's inspection rates rho*_w(c), eq. (S4), online.

    Profiles with rho* = 1 are always inspected. A profile with a fractional
    rate is paced deterministically: an accumulator adds rho* at each arrival
    of that profile and an inspection is made each time it passes 1. This
    keeps the number of inspections close to rho* n_w(c), with less variance
    than a coin flip. Since decisions are taken one declaration at a time,
    without knowing the rest of the week, the agent still does not reach the
    oracle exactly: the gap measures the cost of deciding online.
    """

    name = "informed"

    def __init__(self, ctx: AgentContext) -> None:
        if ctx.target_rates is None:
            raise ValueError("InformedAgent needs ctx.target_rates (provided by the runner)")
        self.ctx = ctx

    def reset(self, n_profiles: int, n_levels: int, rng: np.random.Generator) -> None:
        self.n_profiles, self.n_levels, self.rng = n_profiles, n_levels, rng
        self.week = 0
        self.rates = np.asarray(self.ctx.target_rates(0), dtype=float)
        self.acc = np.full(n_profiles, 0.5)   # start half-way: unbiased rounding

    def act(self, obs: Observation) -> int:
        if obs.budget_level == 0:
            return 0
        rate = self.rates[obs.profile]
        if rate >= 1.0 - 1e-12:
            return 1
        if rate <= 0.0:
            return 0
        self.acc[obs.profile] += rate
        if self.acc[obs.profile] >= 1.0:
            self.acc[obs.profile] -= 1.0
            return 1
        return 0

    def end_of_week(self, feedback: Feedback) -> None:
        self.week += 1
        self.rates = np.asarray(self.ctx.target_rates(self.week), dtype=float)
        self.acc = np.full(self.n_profiles, 0.5)

    def policy_table(self) -> np.ndarray:
        table = np.tile(self.rates[:, None], (1, self.n_levels))
        table[:, 0] = 0.0
        return table

    def estimates(self) -> Optional[np.ndarray]:
        return None


class TableAgent:
    """Deterministic policy: inspect when table[c, b] >= 0.5."""

    name = "table"

    def __init__(self, ctx: AgentContext, table) -> None:
        self.ctx = ctx
        self.table = np.asarray(table, dtype=float)
        expected = (ctx.n_profiles, ctx.n_levels)
        if self.table.shape != expected:
            raise ValueError(f"table must have shape {expected}, got {self.table.shape}")

    def reset(self, n_profiles: int, n_levels: int, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, obs: Observation) -> int:
        return int(self.table[obs.profile, obs.budget_level] >= 0.5)

    def end_of_week(self, feedback: Feedback) -> None:
        return None

    def policy_table(self) -> np.ndarray:
        return (self.table >= 0.5).astype(float)

    def estimates(self) -> Optional[np.ndarray]:
        return None
