"""Decision log, eq. (21): l_t = (t, i, c_t, v, b_t, lambda_w, rule, a_t).

Written from v0 on, so that every later version keeps the same trace. In v0
there is no price lambda (NaN) and no extracted rule (empty string).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from crtsim.interfaces import WeekRecord

COLUMNS = (
    "t", "declaration_id", "week", "profile", "version",
    "budget_level", "lambda", "rule", "action", "forced",
)


class DecisionLog:
    def __init__(self, level: str = "full") -> None:
        if level not in ("full", "inspected_only", "none"):
            raise ValueError(f"Unknown log level: {level}")
        self.level = level
        self._chunks: list[pd.DataFrame] = []
        self._t0 = 0

    def add(self, record: WeekRecord, lam: float = np.nan, rules: Optional[np.ndarray] = None) -> None:
        n = int(record.actions.shape[0])
        t = np.arange(self._t0, self._t0 + n, dtype=np.int64)
        self._t0 += n
        if self.level == "none":
            return
        frame = pd.DataFrame({
            "t": t,
            # Unique and sortable: week * 10^6 + position in the week.
            "declaration_id": record.week * 1_000_000 + np.arange(n, dtype=np.int64),
            "week": np.full(n, record.week, dtype=np.int32),
            "profile": record.profiles.astype(np.int16),
            "version": np.full(n, record.version, dtype=np.int16),
            "budget_level": record.budget_levels.astype(np.int16),
            "lambda": np.full(n, lam, dtype=float),
            "rule": rules if rules is not None else np.full(n, "", dtype=object),
            "action": record.actions.astype(np.int8),
            "forced": record.forced.astype(bool),
        })
        if self.level == "inspected_only":
            frame = frame[(frame["action"] == 1) | frame["forced"]]
        self._chunks.append(frame)

    def to_frame(self) -> pd.DataFrame:
        if not self._chunks:
            return pd.DataFrame(columns=list(COLUMNS))
        return pd.concat(self._chunks, ignore_index=True)

    def write(self, directory: Path) -> Optional[Path]:
        """Parquet if pyarrow is available, compressed CSV otherwise."""
        if self.level == "none":
            return None
        frame = self.to_frame()
        try:
            path = Path(directory) / "decisions.parquet"
            frame.to_parquet(path, index=False)
        except ImportError:
            path = Path(directory) / "decisions.csv.gz"
            frame.to_csv(path, index=False)
        return path
