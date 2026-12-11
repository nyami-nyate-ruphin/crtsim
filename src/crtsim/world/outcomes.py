"""Hidden outcomes y_i and R_i, eq. (S1), from common random numbers.

U_i and G_i are drawn when the declaration arrives, from the "outcomes"
stream only. Whether a declaration is fraudulent is therefore fixed before
any decision, and identical for every agent run with the same seed.
"""

from __future__ import annotations

import numpy as np

from crtsim.interfaces import WeekParams


def draw_outcomes(
    types: np.ndarray,
    params: WeekParams,
    sigma_r: float,
    reward: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = types.shape[0]
    uniforms = rng.random(n)
    multipliers = rng.lognormal(mean=-0.5 * sigma_r**2, sigma=sigma_r, size=n)  # E[G] = 1
    fraud = uniforms < params.p[types]
    if reward == "count":
        recovered = fraud.astype(float)
    else:
        recovered = np.where(fraud, params.mu[types] * multipliers, 0.0)
    return uniforms, multipliers, fraud, recovered
