"""Weekly measures, dynamic regret and recovery time (formulation v2.4, 5.2; spec v2.0, 7.2).

Regret is computed on the agent's own decisions (mandatory reds are shared by
the agent and the oracle), in expectation given the decisions taken:

    Reg_w = J*_w (weekly LP value) - sum_{agent decisions} g(i, a_i)

Summed over weeks it gives the dynamic regret, eq. (19).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from crtsim.interfaces import B, J, R, REGIME_GREEN, V, WeekRecord


def true_cell_rates(batch, n_cells: int) -> np.ndarray:
    """Mean true fraud probability per profile in the week's flow (NaN if empty)."""
    p = batch.fraud_prob if batch.fraud_prob is not None else batch.fraud.astype(float)
    counts = np.bincount(batch.types, minlength=n_cells)
    sums = np.bincount(batch.types, weights=p, minlength=n_cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def _l1(est, truth) -> float:
    est = np.asarray(est, dtype=float)
    ok = np.isfinite(est) & np.isfinite(truth)
    return float(np.abs(est[ok] - truth[ok]).sum()) if ok.any() else np.nan


def week_metrics(record: WeekRecord, oracle_value: float,
                 estimates: Optional[np.ndarray] = None, true_p: Optional[np.ndarray] = None,
                 alarm: bool = False, prices=None, n_random: int = 0) -> dict:
    """One row of weekly.csv. `estimates`: the agent's fraud rate per profile,
    one row per estimator (naive eq. 20, IPW eq. 23); bias = L1 distance to the
    true mean fraud probability per profile."""
    b = record.batch
    agent = ~record.by_rule
    acts = record.actions
    gains_taken = b.gains[np.arange(b.size), acts]
    reward_expected = float(gains_taken[agent].sum())
    n_dec = int(agent.sum())
    controlled = agent & (acts != V)
    green_released = (b.regimes == REGIME_GREEN) & (acts == V) & b.fraud
    fugitive = b.importer_types == 2
    bias = bias_ipw = np.nan
    if estimates is not None and true_p is not None:
        est = np.atleast_2d(np.asarray(estimates, dtype=float))
        bias = _l1(est[0], true_p)
        if est.shape[0] > 1:
            bias_ipw = _l1(est[1], true_p)
    lam = np.full(3, np.nan) if prices is None else np.asarray(prices, dtype=float)
    row = {
        "week": record.week,
        "n_arrivals": b.size,
        "n_mandatory_red": int(record.by_rule.sum()),
        "n_decisions": n_dec,
        "cap_doc": record.capacities_agent[0], "cap_vis": record.capacities_agent[1],
        "cap_pca": record.capacities_agent[2],
        "overflow_vis": record.overflow[1],
        "n_V": int(((acts == V) & agent).sum()), "n_B": int(((acts == B) & agent).sum()),
        "n_J": int(((acts == J) & agent).sum()), "n_R": int(((acts == R) & agent).sum()),
        "n_forced": int(record.forced.sum()),
        "oracle": oracle_value,
        "oracle_rate": oracle_value / n_dec if n_dec else 0.0,
        "reward_expected": reward_expected,
        "regret": oracle_value - reward_expected,
        "reward_realised": float(record.rewards[agent].sum()),
        "recovered_agent": float(record.recovered_actual[agent].sum()),
        "recovered_rule": float(record.recovered_actual[record.by_rule].sum()),
        "recovered_pca": float(record.recovered_actual[acts == B].sum()),
        "fraud_value_total": float(b.recovered.sum()),
        "fraud_count_total": int(b.fraud.sum()),
        "hidden_green_fraud": float(b.recovered[green_released].sum()),
        "hidden_green_count": int(green_released.sum()),
        "release_days_mean": float(record.release_days.mean()),
        "detection_rate": float(record.detected[controlled].mean()) if controlled.any() else np.nan,
        "fugitive_declarations": int(fugitive.sum()),
        "presumed_fugitive": int(record.presumed_fugitive.sum()),
        "fugitive_flagged": int((record.presumed_fugitive & fugitive).sum()),
        "fugitive_fraud_value": float(b.recovered[fugitive].sum()),
        "fugitive_fraud_recovered": float(record.recovered_actual[fugitive].sum()),
        "reserve_used_doc": record.reserve_used[0], "reserve_used_vis": record.reserve_used[1],
        "selection_bias": bias,
        "selection_bias_ipw": bias_ipw,
        "alarm": int(bool(alarm)),
        "n_random": int(n_random),
        "lambda_doc": lam[0], "lambda_vis": lam[1], "lambda_pca": lam[2],
    }
    return row


class CoverageTracker:
    """Share of active importers (and brokers) controlled at least once over a window."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.seen: list[tuple[set, set, set, set]] = []

    def add(self, record: WeekRecord) -> tuple[float, float]:
        b = record.batch
        controlled = record.actions != V
        self.seen.append((set(b.importers.tolist()), set(b.importers[controlled].tolist()),
                          set(b.brokers.tolist()), set(b.brokers[controlled].tolist())))
        recent = self.seen[-self.window:]
        imp_all = set().union(*(s[0] for s in recent))
        imp_ctl = set().union(*(s[1] for s in recent))
        brk_all = set().union(*(s[2] for s in recent))
        brk_ctl = set().union(*(s[3] for s in recent))
        return (len(imp_ctl) / len(imp_all) if imp_all else np.nan,
                len(brk_ctl) / len(brk_all) if brk_all else np.nan)


def relative_gap(weekly: pd.DataFrame, start: int, stop: int) -> float:
    """Regret over weeks [start, stop) as a share of the oracle value, eq. (19a)."""
    oracle = float(weekly["oracle"].iloc[start:stop].sum())
    regret = float(weekly["regret"].iloc[start:stop].sum())
    return regret / oracle if oracle > 0 else np.nan


def recovery_times(weekly: pd.DataFrame, change_weeks: list[int], epsilon: float,
                   smoothing: int, reference_weeks: int, settle_weeks: int = 0) -> list[dict]:
    """Recovery time vartheta_j after each rupture, eq. (19b), formulation v2.4.

    The agent is compared with itself: it has recovered when its gap to the
    oracle, averaged over `smoothing` weeks, is back within `epsilon` of the
    gap it had over the `reference_weeks` weeks before the rupture (fewer if
    the previous rupture is closer). The search stops at the next rupture or
    at the horizon; a rupture without recovery is censored. For a gradual
    drift, `settle_weeks` is its length D: the reference stays before the
    drift starts and the count starts once the new regime is in place. A
    change that leaves no full window before the next one or the horizon is
    marked `measurable = False`, not censored. When the previous
    rupture is censored, the reference level is already degraded: the entry
    is flagged with `previous_censored`.
    """
    W = len(weekly)
    out = []
    bounds = list(change_weeks) + [W]
    for j, start in enumerate(change_weeks):
        previous = change_weeks[j - 1] if j > 0 else 0
        ref_start = max(previous, start - reference_weeks)
        reference = relative_gap(weekly, ref_start, start) if start > ref_start else np.nan
        stop = bounds[j + 1]
        gaps = []
        if np.isfinite(reference):
            gaps = [relative_gap(weekly, w, w + smoothing)
                    for w in range(min(start + settle_weeks, stop), stop - smoothing + 1)]
        # no full window before the next rupture or the horizon: nothing to measure
        measurable = len(gaps) > 0
        tau, censored = np.nan, measurable
        peak = float(np.nanmax(gaps)) if measurable else np.nan
        for u, g in enumerate(gaps):
            if g <= reference + epsilon:
                tau, censored = float(u), False
                break
        out.append({"rupture_week": int(start), "reference_gap": reference,
                    "peak_gap": peak, "tau": tau, "censored": censored,
                    "measurable": measurable,
                    "previous_censored": bool(j > 0 and out[j - 1]["censored"])})
    return out


def detection_delays(alarm_weeks: list[int], change_weeks: list[int], horizon: int,
                     settle_weeks: int = 0, window: int = 8) -> tuple[list[dict], dict]:
    """Detection delay after each change, eq. (24), and false alarms.

    The delay is counted from the start of the change; the search stops at the
    next change or the horizon (censored if no alarm). An alarm is explained
    when it falls between the start of a change and `window` weeks after its
    end (`settle_weeks` for a drift); the others are false alarms.
    """
    alarms = sorted(int(a) for a in alarm_weeks)
    bounds = list(change_weeks) + [horizon]
    delays = []
    for j, start in enumerate(change_weeks):
        stop = bounds[j + 1]
        hits = [a for a in alarms if start <= a < stop]
        delays.append({"change_week": int(start),
                       "delay": float(hits[0] - start) if hits else np.nan,
                       "censored": not hits})
    explained = [any(s <= a < s + settle_weeks + window for s in change_weeks) for a in alarms]
    n_false = int(sum(not e for e in explained))
    quiet_weeks = horizon - sum(min(horizon, s + settle_weeks + window) - s for s in change_weeks)
    stats = {
        "alarms": len(alarms),
        "false_alarms": n_false,
        "false_alarm_share": n_false / len(alarms) if alarms else np.nan,
        "false_alarms_per_52_quiet_weeks": 52.0 * n_false / max(1, quiet_weeks),
    }
    return delays, stats


def summarise(weekly: pd.DataFrame, change_weeks: list[int], variation, epsilon: float,
              smoothing: int, reference_weeks: int, settle_weeks: int = 0,
              detection_window: int = 8) -> dict:
    oracle_total = float(weekly["oracle"].sum())
    regret_total = float(weekly["regret"].sum())
    rec = recovery_times(weekly, change_weeks, epsilon, smoothing, reference_weeks, settle_weeks)
    taus = [r["tau"] for r in rec if not r["censored"]]
    fraud_green = float(weekly["hidden_green_fraud"].sum())
    alarm_weeks = weekly.loc[weekly.get("alarm", pd.Series(0, index=weekly.index)) > 0, "week"].tolist()
    delays, alarm_stats = detection_delays(alarm_weeks, change_weeks, len(weekly),
                                           settle_weeks, detection_window)
    found = [d["delay"] for d in delays if not d["censored"]]
    return {
        "detection": delays,
        "detection_delay_mean": float(np.mean(found)) if found else np.nan,
        "detection_censored": int(sum(d["censored"] for d in delays)),
        **alarm_stats,
        "selection_bias_mean": float(np.nanmean(weekly["selection_bias"])) if weekly["selection_bias"].notna().any() else np.nan,
        "selection_bias_ipw_mean": float(np.nanmean(weekly["selection_bias_ipw"])) if weekly["selection_bias_ipw"].notna().any() else np.nan,
        "random_controls": int(weekly["n_random"].sum()),
        "random_cost_total": float(weekly["random_cost"].sum()) if "random_cost" in weekly else np.nan,
        "random_cost_per_control": (float(weekly["random_cost"].sum()) / max(1, int(weekly["n_random"].sum())))
        if "random_cost" in weekly else np.nan,
        "random_cost_share_of_oracle": (float(weekly["random_cost"].sum()) / float(weekly["oracle"].sum()))
        if "random_cost" in weekly else np.nan,
        "weeks": int(len(weekly)),
        "dynamic_regret": regret_total,
        "regret_share_of_oracle": regret_total / oracle_total if oracle_total > 0 else np.nan,
        "oracle_total": oracle_total,
        "reward_expected_total": float(weekly["reward_expected"].sum()),
        "reward_realised_total": float(weekly["reward_realised"].sum()),
        "recovered_agent_total": float(weekly["recovered_agent"].sum()),
        "recovered_rule_total": float(weekly["recovered_rule"].sum()),
        "recovered_pca_total": float(weekly["recovered_pca"].sum()),
        "fraud_value_total": float(weekly["fraud_value_total"].sum()),
        "hidden_green_fraud_total": fraud_green,
        "hidden_green_share_of_fraud": fraud_green / float(weekly["fraud_value_total"].sum()),
        "release_days_mean": float(weekly["release_days_mean"].mean()),
        "detection_rate": float(weekly["detection_rate"].mean()),
        "forced_reorientations": int(weekly["n_forced"].sum()),
        "coverage_importers_mean": float(weekly["coverage_importers"].mean()),
        "coverage_brokers_mean": float(weekly["coverage_brokers"].mean()),
        "fugitive_fraud_share_recovered": float(weekly["fugitive_fraud_recovered"].sum())
        / max(1e-12, float(weekly["fugitive_fraud_value"].sum())),
        "delta_R": variation[0], "delta_P": variation[1], "delta_T": variation[2],
        "change_weeks": list(map(int, change_weeks)),
        "recovery": rec,
        "recovery_mean": float(np.mean(taus)) if taus else np.nan,
        "recovery_censored": int(sum(r["censored"] for r in rec)),
    }
