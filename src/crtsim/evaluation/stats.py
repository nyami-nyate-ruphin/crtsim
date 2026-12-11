"""Statistical protocol (spec, section 7.4): bootstrap intervals, paired tests."""

from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(
    values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    if x.size == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_wilcoxon(a, b) -> dict:
    """Seed-by-seed comparison of two agents (common random numbers)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if np.allclose(diff, 0):
        return {"mean_diff": 0.0, "statistic": np.nan, "p_value": 1.0, "n": int(diff.size)}
    res = stats.wilcoxon(a, b)
    return {
        "mean_diff": float(diff.mean()),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": int(diff.size),
    }
