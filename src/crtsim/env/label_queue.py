"""Delayed revelation of control results, eq. (4).

Yellow and red results are known at the end of the week of the control;
blue (post-clearance) results after `pca_delay_weeks` weeks.
"""

from __future__ import annotations

from collections import defaultdict


class LabelQueue:
    def __init__(self) -> None:
        self._due: dict[int, list] = defaultdict(list)

    def push(self, reveal_week: int, item) -> None:
        self._due[reveal_week].append(item)

    def pop(self, week: int) -> list:
        return self._due.pop(week, [])

    def pending(self) -> int:
        return sum(len(v) for v in self._due.values())
