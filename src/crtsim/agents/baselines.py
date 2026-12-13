"""Simple policies (spec v2.0, section 8).

- RandomAgent: picks channels at random, in proportion to the capacities.
- InformedAgent: plays the oracle's channel for each declaration. Test only:
  it is the floor that any online policy can reach.
- StaticRuleAgent: a fixed channel per profile. Used for tests, and in v4 to
  replay extracted rules.

Agents import nothing from crtsim except `interfaces`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.interfaces import B, J, R, V, AgentContext, Feedback, Observation


class _Base:
    name = "base"

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        self.ctx, self.rng = ctx, rng

    def end_of_week(self, feedback: Feedback) -> None:
        return None

    def policy_table(self) -> Optional[np.ndarray]:
        return None

    def estimates(self) -> Optional[np.ndarray]:
        return None

    def alarms(self) -> list:
        return []

    @staticmethod
    def _admissible(obs: Observation, action: int) -> int:
        return action if obs.action_mask[action] else V


class RandomAgent(_Base):
    name = "random"

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        super().reset(ctx, rng)
        doc, vis, pca = ctx.capacity_shares
        self.cum = np.cumsum([vis, max(0.0, doc - vis), pca])     # R, J, B

    def act(self, obs: Observation) -> int:
        u = self.rng.random()
        if u < self.cum[0]:
            a = R
        elif u < self.cum[1]:
            a = J
        elif u < self.cum[2]:
            a = B
        else:
            a = V
        return self._admissible(obs, a)


class InformedAgent(_Base):
    name = "informed"

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        if ctx.oracle_action is None:
            raise ValueError("InformedAgent needs ctx.oracle_action (set by the runner)")
        super().reset(ctx, rng)

    def act(self, obs: Observation) -> int:
        return self._admissible(obs, int(self.ctx.oracle_action()))


class StaticRuleAgent(_Base):
    """Channel per profile, e.g. params {"profile_channels": [3, 0, 2, 0, 0, 1, 0, 0]}."""

    name = "static"

    def __init__(self, profile_channels) -> None:
        self.profile_channels = [int(a) for a in profile_channels]

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        if len(self.profile_channels) != ctx.n_profiles:
            raise ValueError("profile_channels needs one channel per profile")
        super().reset(ctx, rng)

    def act(self, obs: Observation) -> int:
        return self._admissible(obs, self.profile_channels[obs.profile])

    def policy_table(self) -> Optional[np.ndarray]:
        return np.asarray(self.profile_channels)
