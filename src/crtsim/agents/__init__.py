"""Agent registry. Agents only depend on `crtsim.interfaces`."""

from __future__ import annotations

from typing import Any, Mapping

from crtsim.agents.baselines import InformedAgent, RandomAgent, TableAgent
from crtsim.interfaces import AgentContext

REGISTRY = {
    "random": RandomAgent,
    "informed": InformedAgent,
    "table": TableAgent,
}


def make_agent(name: str, params: Mapping[str, Any], ctx: AgentContext):
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown agent '{name}'. Available: {sorted(REGISTRY)}") from None
    return cls(ctx, **dict(params or {}))


__all__ = ["REGISTRY", "make_agent", "RandomAgent", "InformedAgent", "TableAgent"]
