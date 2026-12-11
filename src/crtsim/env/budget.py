"""Weekly inspection budget, eqs. (1), (5), (6) and (S3)."""

from __future__ import annotations

import math


class WeeklyBudget:
    def __init__(self, beta: float, levels: int) -> None:
        self.beta = beta
        self.levels = levels          # B
        self.capacity = 0             # K_w
        self.remaining = 0            # k_t

    def start_week(self, n_declarations: int) -> int:
        """K_w = floor(beta * N_w); the budget is reset to 1 each week, eq. (6)."""
        capacity = math.floor(self.beta * n_declarations)
        if capacity < 1:
            raise ValueError(
                f"K_w = floor({self.beta} * {n_declarations}) < 1: budget too small for this week"
            )
        self.capacity = capacity
        self.remaining = capacity
        return capacity

    def level(self) -> int:
        """Index of b_t in {0, ..., B}: ceil(B * k_t / K_w), eq. (S3).

        The ceiling guarantees that level 0 means an exhausted budget.
        """
        return -(-self.levels * self.remaining // self.capacity)

    def can_inspect(self) -> bool:
        return self.remaining > 0

    def consume(self) -> None:
        if self.remaining <= 0:
            raise RuntimeError("No inspection budget left")
        self.remaining -= 1
