"""Three weekly capacities, eqs. (2), (3) and (10).

Mandatory reds are served first. A share of the remaining documentary and
physical capacity is reserved for presumed fugitives; ordinary declarations
cannot use it until a given share of the week has passed, after which what
is left of the reserve is released to everyone.
"""

from __future__ import annotations

import math

import numpy as np

from crtsim.config import CapacityConfig
from crtsim.interfaces import USAGE

DOC, VIS, PCA = 0, 1, 2


class WeeklyCapacities:
    def __init__(self, cfg: CapacityConfig) -> None:
        self.cfg = cfg
        self.shares = np.array([cfg.doc, cfg.vis, cfg.pca])
        self.levels = cfg.levels

    def start_week(self, n_declarations: int, n_mandatory_red: int) -> None:
        self.total = np.floor(self.shares * n_declarations).astype(np.int64)
        use_red = n_mandatory_red * USAGE[3]                        # doc and vis
        self.overflow = np.maximum(0, use_red - self.total)
        self.agent_total = np.maximum(0, self.total - use_red)      # eq. (3)
        reserve = np.zeros(3, dtype=np.int64)
        for k in (DOC, VIS):
            reserve[k] = math.ceil(self.cfg.fugitive_reserve * self.agent_total[k])
        self.reserve = reserve
        self.general = self.agent_total - reserve
        self.reserve_used = np.zeros(3, dtype=np.int64)
        self.released = False

    def release_reserve(self) -> None:
        if not self.released:
            self.general += self.reserve
            self.reserve[:] = 0
            self.released = True

    def available(self, fugitive: bool) -> np.ndarray:
        return self.general + (self.reserve if fugitive else 0)

    def can_use(self, action: int, fugitive: bool) -> bool:
        need = USAGE[action]
        return bool(np.all(self.available(fugitive) >= need))

    def mask(self, fugitive: bool) -> np.ndarray:
        avail = self.available(fugitive)
        return np.all(USAGE <= avail, axis=1)

    def consume(self, action: int, fugitive: bool) -> None:
        need = USAGE[action].copy()
        if fugitive:
            from_reserve = np.minimum(need, self.reserve)
            self.reserve -= from_reserve
            self.reserve_used += from_reserve
            need -= from_reserve
        if np.any(self.general < need):
            raise RuntimeError("capacity exceeded")
        self.general -= need

    def level_indices(self) -> tuple:
        """Remaining share of each capacity, ceil(B * k / K): 0 means exhausted."""
        remaining = self.general + self.reserve
        out = []
        for k in range(3):
            if self.agent_total[k] == 0:
                out.append(0)
            else:
                out.append(int(-(-self.levels * remaining[k] // self.agent_total[k])))
        return tuple(out)
