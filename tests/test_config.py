"""Configuration validation (principle P3) and source tags (principle P7)."""

import pytest

from crtsim.config import ConfigError, config_hash, source_table
from tests.conftest import make_cfg

TAGS = {"dgda_procedure", "dgda_staff", "wto_tfa", "proposal", "assumption"}


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError):
        make_cfg(**{"world.fraud_rte": 0.05})


def test_capacity_below_one_is_rejected():
    with pytest.raises(ConfigError):
        make_cfg(**{"capacities.pca": 0.001, "simulation.declarations_per_week": 500})


def test_visit_capacity_cannot_exceed_documentary():
    with pytest.raises(ConfigError):
        make_cfg(**{"capacities.vis": 0.2, "capacities.doc": 0.1})


def test_string_overrides_are_parsed():
    cfg = make_cfg("S1", **{"capacities.vis": "0.04", "scenario.change_weeks": "[10]"})
    assert cfg.capacities.vis == 0.04
    assert cfg.scenario.change_weeks == (10,)


def test_hash_ignores_output_location_but_not_seed():
    a = make_cfg(**{"run.results_dir": "x"})
    b = make_cfg(**{"run.results_dir": "y"})
    c = make_cfg(**{"run.seed": 8})
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)


def test_every_parameter_group_has_a_known_source():
    table = source_table(make_cfg())
    assert len(table) > 0
    assert {row["source"] for row in table} <= TAGS


def test_all_scenarios_load():
    for sc in ("S0", "S1", "S2", "S3", "S4"):
        assert make_cfg(sc, **{"simulation.weeks": 104}).scenario.name == sc
