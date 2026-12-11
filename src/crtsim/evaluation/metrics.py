"""Weekly metrics, dynamic regret and recovery time (spec, section 7).

Regret is computed in expectation given the decisions taken, eq. (S5):

    Reg_w = N_w J*_w - sum_{t in w} a_t (p_w(k_t) mu_w(k_t) - kappa)

Summed over weeks it gives the dynamic regret of eq. (16). The realised
version (with y_t R_t) is kept as a check.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from crtsim.evaluation.oracle import clairvoyant_value, expected_gain, oracle_rate
from crtsim.interfaces import WeekParams, WeekRecord


def week_metrics(
    record: WeekRecord,
    params: WeekParams,
    kappa: float,
    n_types: int,
    estimates: Optional[np.ndarray] = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """One row of weekly.csv, plus arrivals and inspections per profile."""
    n = int(record.types.shape[0])
    capacity = int(record.capacity)
    gain = expected_gain(params, kappa)
    j_star, _ = oracle_rate(params, kappa, capacity / n)   # effective capacity K_w / N_w
    oracle_total = n * j_star
    type_counts = np.bincount(record.types, minlength=n_types)

    inspected = record.actions == 1
    reward_expected = float(gain[record.types][inspected].sum())
    reward_realised = float(record.rewards.sum())

    arrivals = np.bincount(record.profiles, minlength=n_types)
    inspections = np.bincount(record.profiles[inspected], minlength=n_types)

    bias = np.nan
    if estimates is not None:
        bias = float(np.abs(np.asarray(estimates) - params.p).sum())   # ||p_hat - p||_1

    row = {
        "week": record.week,
        "version": record.version,
        "n_arrivals": n,
        "capacity": capacity,
        "n_inspected": int(inspected.sum()),
        "n_forced": int(record.forced.sum()),
        "budget_use": float(inspected.sum() / capacity),
        "n_fraud_total": int(record.fraud.sum()),
        "n_fraud_detected": int((record.fraud & inspected).sum()),
        "recovered": float(record.recovered[inspected].sum()),
        "oracle_rate": j_star,
        "oracle": oracle_total,
        "oracle_clairvoyant": clairvoyant_value(type_counts, gain, capacity),
        "reward_expected": reward_expected,
        "reward_realised": reward_realised,
        "regret": oracle_total - reward_expected,
        "regret_realised": oracle_total - reward_realised,
        "fraud_rate_effective": float(np.sum(params.q * params.p)),
        "selection_bias": bias,
    }
    return row, arrivals, inspections


def coverage(inspections: np.ndarray, window: int) -> np.ndarray:
    """Share of profiles inspected at least once over the last `window` weeks."""
    seen = inspections > 0
    out = np.empty(seen.shape[0])
    for w in range(seen.shape[0]):
        out[w] = seen[max(0, w - window + 1): w + 1].any(axis=0).mean()
    return out


def recovery_times(
    weekly: pd.DataFrame,
    change_weeks: list[int],
    epsilon: float,
    smoothing: int,
) -> list[dict]:
    """Recovery time tau_j after each rupture, eq. (17).

    The per-declaration gap J*_w - J_hat_w is averaged over the `smoothing`
    weeks that start at w_j + tau. Recovery is reached when this average is
    at most epsilon times the average J* over the same weeks. A recovery that
    would need weeks beyond the next rupture (or the horizon) is censored.
    """
    n = weekly["n_arrivals"].to_numpy(float)
    gap = (weekly["regret"].to_numpy(float)) / n
    j_star = weekly["oracle_rate"].to_numpy(float)
    W = len(weekly)
    out = []
    bounds = list(change_weeks) + [W]
    for j, start in enumerate(change_weeks):
        stop = bounds[j + 1]
        tau, censored = np.nan, True
        for w in range(start, stop - smoothing + 1):
            window = slice(w, w + smoothing)
            if gap[window].mean() <= epsilon * j_star[window].mean():
                tau, censored = float(w - start), False
                break
        out.append({"rupture_week": int(start), "tau": tau, "censored": censored})
    return out


def summarise(
    weekly: pd.DataFrame,
    change_weeks: list[int],
    variation: tuple[float, float, float],
    epsilon: float,
    smoothing: int,
) -> dict:
    oracle_total = float(weekly["oracle"].sum())
    regret_total = float(weekly["regret"].sum())
    inspected = float(weekly["n_inspected"].sum())
    rec = recovery_times(weekly, change_weeks, epsilon, smoothing)
    taus = [r["tau"] for r in rec if not r["censored"]]
    return {
        "weeks": int(len(weekly)),
        "dynamic_regret": regret_total,
        "dynamic_regret_realised": float(weekly["regret_realised"].sum()),
        "regret_share_of_oracle": regret_total / oracle_total if oracle_total > 0 else np.nan,
        "mean_weekly_regret": float(weekly["regret"].mean()),
        "oracle_total": oracle_total,
        "clairvoyant_total": float(weekly["oracle_clairvoyant"].sum()),
        "reward_expected_total": float(weekly["reward_expected"].sum()),
        "reward_realised_total": float(weekly["reward_realised"].sum()),
        "recovered_total": float(weekly["recovered"].sum()),
        "detection_rate": float(weekly["n_fraud_detected"].sum() / inspected) if inspected else np.nan,
        "budget_use_mean": float(weekly["budget_use"].mean()),
        "forced_releases": int(weekly["n_forced"].sum()),
        "coverage_mean": float(weekly["coverage"].mean()),
        "delta_R": variation[0],
        "delta_P": variation[1],
        "delta_T": variation[2],
        "change_weeks": list(map(int, change_weeks)),
        "recovery": rec,
        "recovery_mean": float(np.mean(taus)) if taus else np.nan,
        "recovery_censored": int(sum(r["censored"] for r in rec)),
    }
