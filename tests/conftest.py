"""Shared helpers: small configurations so that the test suite stays fast."""

from __future__ import annotations

from pathlib import Path

import pytest

from crtsim.experiments.sweep import build_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def make_cfg(scenario: str = "S0", agent: str = "random", **overrides):
    """Small default: 30 weeks of 500 declarations."""
    base = {"simulation.weeks": 30, "simulation.declarations_per_week": 500, "run.seed": 7}
    base.update(overrides)
    return build_config(CONFIGS, scenario, agent, base)


@pytest.fixture
def cfg_factory():
    return make_cfg
