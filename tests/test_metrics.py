"""Recovery time relative to the agent's own pre-rupture level, eq. (19b)."""

import numpy as np
import pandas as pd

from crtsim.evaluation.metrics import recovery_times


def frame(regret):
    regret = np.asarray(regret, dtype=float)
    return pd.DataFrame({"oracle": np.ones_like(regret), "regret": regret})


def test_recovery_by_hand():
    regret = [0.5] * 10 + [0.9] * 4 + [0.52] * 10
    rec = recovery_times(frame(regret), [10], epsilon=0.05, smoothing=2, reference_weeks=8)[0]
    assert np.isclose(rec["reference_gap"], 0.5)
    assert np.isclose(rec["peak_gap"], 0.9)
    assert rec["tau"] == 4.0 and not rec["censored"]


def test_agent_that_does_not_suffer_recovers_at_once():
    """A poor but unaffected agent recovers at u = 0 (the old absolute rule
    censored it whenever its gap stayed above epsilon)."""
    rec = recovery_times(frame([0.5] * 30), [10], 0.05, 4, 8)[0]
    assert rec["tau"] == 0.0 and not rec["censored"]


def test_censored_until_next_rupture():
    regret = [0.2] * 10 + [0.8] * 10 + [0.2] * 10
    rec = recovery_times(frame(regret), [10, 20], 0.05, 2, 8)
    assert rec[0]["censored"] and np.isnan(rec[0]["tau"])
    # reference window of the second rupture stops at the first one
    assert np.isclose(rec[1]["reference_gap"], 0.8)
    assert rec[1]["tau"] == 0.0 and rec[1]["previous_censored"]


def test_drift_is_measured_from_its_end():
    """Gradual drift over D = 6 weeks from week 10: the gap grows during the
    drift, so counting from its start would report a trivial recovery."""
    regret = [0.3] * 10 + [0.3, 0.35, 0.4, 0.5, 0.6, 0.7] + [0.7] * 3 + [0.32] * 10
    rec0 = recovery_times(frame(regret), [10], 0.05, 2, 8)[0]
    rec = recovery_times(frame(regret), [10], 0.05, 2, 8, settle_weeks=6)[0]
    assert rec0["tau"] == 0.0
    assert rec["tau"] == 3.0 and np.isclose(rec["peak_gap"], 0.7)


def test_change_ending_at_horizon_is_not_measurable():
    regret = [0.3] * 24
    rec = recovery_times(frame(regret), [18], 0.05, 4, 8, settle_weeks=6)[0]
    assert not rec["measurable"] and not rec["censored"] and np.isnan(rec["tau"])
