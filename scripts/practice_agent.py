"""Simulated current selectivity followed as it is (plan v2.2, amendment A3).

The declaration goes to the channel that the simulated ASYCUDA selectivity
proposes, in all weeks; to green when that channel is closed. `rule_tree`
imitates these channels with a decision tree and, because controls are rare,
ends up proposing few of them.
"""

from __future__ import annotations

from crtsim.agents import REGISTRY
from crtsim.agents import references as ref
from crtsim.interfaces import V


class FollowChannelAgent(ref.RuleTreeAgent):
    name = "follow_channel"

    def act(self, obs):
        a = int(ref._SYDONIA_TO_ACTION[int(obs.features[-1])])
        return a if obs.action_mask[a] else V

    def end_of_week(self, feedback):
        pass


REGISTRY["follow_channel"] = FollowChannelAgent
