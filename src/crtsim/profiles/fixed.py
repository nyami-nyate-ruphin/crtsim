"""Fixed profiles: each profile is a latent type (versions v0 to v3).

This representation is exact, so it isolates the question of adaptation from
the question of representation. Learned profiles come in v4.
"""

from __future__ import annotations

import numpy as np

from crtsim.interfaces import WeekBatch


class FixedProfiles:
    def __init__(self, n_types: int, refit_period: int) -> None:
        self.n_profiles = n_types
        self.refit_period = refit_period

    def assign(self, batch: WeekBatch) -> np.ndarray:
        """c_i = k_i."""
        return batch.types.copy()

    def version(self, week: int) -> int:
        """v(w) = floor(w / L). Kept for the decision log, eq. (21)."""
        return week // self.refit_period

    def mapping(self, version: int) -> np.ndarray:
        """sigma_v is the identity when profiles never change."""
        return np.arange(self.n_profiles)
