"""Configuration validation (principle P3)."""

import pytest

from crtsim.config import ConfigError, config_hash
from tests.conftest import make_cfg


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError):
        make_cfg(**{"world.fraud_rte": 0.05})


def test_capacity_below_one_is_rejected():
    with pytest.raises(ConfigError):
        make_cfg(**{"budget.beta": 0.001, "simulation.declarations_per_week": 500})


def test_string_overrides_are_parsed():
    cfg = make_cfg("S1", **{"budget.beta": "0.1", "scenario.change_weeks": "[10]"})
    assert cfg.budget.beta == 0.1
    assert cfg.scenario.change_weeks == (10,)


def test_hash_ignores_output_location_but_not_seed():
    a = make_cfg(**{"run.results_dir": "x"})
    b = make_cfg(**{"run.results_dir": "y"})
    c = make_cfg(**{"run.seed": 8})
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)
