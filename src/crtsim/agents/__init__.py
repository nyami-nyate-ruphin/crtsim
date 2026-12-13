"""Agent registry. Agents only depend on `crtsim.interfaces`."""

from __future__ import annotations

from typing import Any, Mapping

from crtsim.agents.baselines import InformedAgent, RandomAgent, StaticRuleAgent
from crtsim.agents.references import RuleTreeAgent, XGBoostAgent

REGISTRY = {
    "random": RandomAgent,
    "informed": InformedAgent,
    "static": StaticRuleAgent,
    "rule_tree": RuleTreeAgent,
    "xgboost": XGBoostAgent,
}


def make_agent(name: str, params: Mapping[str, Any]):
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown agent '{name}'. Available: {sorted(REGISTRY)}") from None
    return cls(**dict(params or {}))


__all__ = ["REGISTRY", "make_agent", "RandomAgent", "InformedAgent", "StaticRuleAgent",
           "RuleTreeAgent", "XGBoostAgent"]
