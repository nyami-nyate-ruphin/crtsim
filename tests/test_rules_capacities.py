"""Legal routing (eq. 1), capacities (eqs. 2-3, 10), registry (eqs. 6-7), queue (eq. 4)."""

import numpy as np
import pytest

from crtsim.config import CapacityConfig, RegistryConfig
from crtsim.env.capacities import WeeklyCapacities
from crtsim.env.label_queue import LabelQueue
from crtsim.env.legal_rules import legal_mask, legal_masks
from crtsim.env.registry import OperatorRegistry
from crtsim.interfaces import B, J, R, V, REGIME_DISCRETIONARY, REGIME_GREEN, REGIME_RED


def test_legal_masks():
    assert legal_mask(REGIME_RED, False).tolist() == [False, False, False, True]
    assert legal_mask(REGIME_RED, True).tolist() == [False, False, False, True]
    assert legal_mask(REGIME_GREEN, False).tolist() == [True, True, False, False]
    assert legal_mask(REGIME_GREEN, True).tolist() == [True] * 4     # fugitive status prevails
    assert legal_mask(REGIME_DISCRETIONARY, False).tolist() == [True] * 4
    regimes = np.array([0, 0, 1, 2, 2])
    fug = np.array([False, True, False, True, False])
    expected = np.array([legal_mask(r, f) for r, f in zip(regimes, fug)])
    assert np.array_equal(legal_masks(regimes, fug), expected)


def caps(**kw):
    base = dict(doc=0.10, vis=0.05, pca=0.02, levels=4, fugitive_reserve=0.2, reserve_release=0.75)
    base.update(kw)
    c = WeeklyCapacities(CapacityConfig(**base))
    return c


def test_mandatory_reds_are_served_first():
    c = caps()
    c.start_week(1000, 30)                      # totals 100 / 50 / 20
    assert c.total.tolist() == [100, 50, 20]
    assert c.agent_total.tolist() == [70, 20, 20]
    assert c.overflow.tolist() == [0, 0, 0]
    c.start_week(1000, 60)                      # more reds than visit capacity
    assert c.agent_total.tolist() == [40, 0, 20]
    assert c.overflow.tolist() == [0, 10, 0]
    assert not c.mask(fugitive=True)[R]


def test_fugitive_reserve_until_release():
    c = caps()
    c.start_week(1000, 0)                       # agent 100 / 50 / 20; reserve 20 / 10
    assert c.reserve.tolist() == [20, 10, 0]
    for _ in range(40):
        c.consume(R, fugitive=False)            # general visit capacity: 40
    assert not c.mask(fugitive=False)[R]
    assert c.mask(fugitive=True)[R]
    with pytest.raises(RuntimeError):
        c.consume(R, fugitive=False)
    c.consume(R, fugitive=True)
    assert c.reserve_used.tolist() == [1, 1, 0]
    c.release_reserve()
    assert c.mask(fugitive=False)[R]


def test_capacity_use_and_levels():
    c = caps(fugitive_reserve=0.0)
    c.start_week(1000, 0)
    assert c.level_indices() == (4, 4, 4)
    for _ in range(20):
        c.consume(B, fugitive=False)
    assert c.level_indices()[2] == 0 and not c.mask(False)[B]
    for _ in range(50):
        c.consume(J, fugitive=False)
    assert c.general.tolist() == [50, 50, 0]
    assert c.level_indices()[0] == 2
    c.consume(V, fugitive=False)
    assert c.general.tolist() == [50, 50, 0]


def test_registry_classes():
    reg = OperatorRegistry(RegistryConfig(fugitive_max_age=8, fugitive_max_declarations=3,
                                          occasional_rate=0.5, min_controls=2,
                                          irregular_threshold=0.2), n_brokers=3)
    assert reg.presumed_fugitive(0, 10)                       # never seen
    assert reg.importer_class(0, 10) == 0
    for w in range(10, 14):
        reg.record_declaration(0, 1, w)
    assert not reg.presumed_fugitive(0, 14)                   # four declarations
    assert reg.importer_class(0, 14) == 2                     # about one a week
    reg.record_declaration(5, 2, 0)
    reg.record_declaration(5, 2, 1)
    reg.record_declaration(5, 2, 2)
    assert reg.importer_class(5, 40) == 1                     # three in 41 weeks
    reg.record_result(0, 1, irregular=True)
    assert reg.importer_class(0, 14) == 2                     # one control is not enough
    assert reg.broker_class(1) == 0
    reg.record_result(0, 1, irregular=False)
    assert reg.importer_class(0, 14) == 3                     # 1 of 2 irregular
    assert reg.broker_class(1) == 2
    for _ in range(8):
        reg.record_result(0, 1, irregular=False)
    assert reg.broker_class(1) == 1


def test_label_queue():
    q = LabelQueue()
    q.push(3, "a")
    q.push(1, "b")
    q.push(3, "c")
    assert q.pending() == 3
    assert q.pop(2) == []
    assert q.pop(3) == ["a", "c"]
    assert q.pop(3) == []
    assert q.pending() == 1
