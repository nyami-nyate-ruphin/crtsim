"""Decision log, eq. (26) of the formulation v2.4:

    l_t = (t, i, m, g, c_t, v, e_t, z_t, rho_t, b_t, lambda_w, origin, rule, a_t, certificate)

Origin: "rule_red" (mandatory red by HS rule), "agent", "forced" (the agent's
choice was not admissible) or "random" (a random control, eq. 22). v1
agents have no prices lambda (NaN). No extracted rule before v4 (empty). The certificate is identified by the declaration id;
the week its result becomes known is kept as `reveal_week`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from crtsim.interfaces import WeekRecord

COLUMNS = (
    "t", "declaration_id", "week", "importer", "broker", "profile", "version",
    "importer_class", "broker_class", "regime", "presumed_fugitive",
    "level_doc", "level_vis", "level_pca", "lambda_doc", "lambda_vis", "lambda_pca",
    "origin", "rule",
    "proposed", "action", "reveal_week",
)


class DecisionLog:
    def __init__(self, level: str = "full") -> None:
        if level not in ("full", "inspected_only", "none"):
            raise ValueError(f"Unknown log level: {level}")
        self.level = level
        self._chunks: list[pd.DataFrame] = []
        self._t0 = 0

    def add(self, record: WeekRecord, version: int = 0, lam=None, explored=None) -> None:
        """`lam`: prices (doc, vis, pca) used this week; `explored`: boolean per
        declaration, True for random controls (eq. 22)."""
        b = record.batch
        n = b.size
        t = np.arange(self._t0, self._t0 + n, dtype=np.int64)
        self._t0 += n
        if self.level == "none":
            return
        origin = np.where(record.by_rule, "rule_red", np.where(record.forced, "forced", "agent"))
        if explored is not None:
            origin = np.where(np.asarray(explored, dtype=bool), "random", origin)
        lam = np.full(3, np.nan) if lam is None else np.asarray(lam, dtype=float)
        frame = pd.DataFrame({
            "t": t,
            "declaration_id": record.week * 1_000_000 + np.arange(n, dtype=np.int64),
            "week": np.full(n, record.week, dtype=np.int32),
            "importer": b.importers.astype(np.int64),
            "broker": b.brokers.astype(np.int32),
            "profile": b.types.astype(np.int16),
            "version": np.full(n, version, dtype=np.int16),
            "importer_class": record.importer_class.astype(np.int8),
            "broker_class": record.broker_class.astype(np.int8),
            "regime": b.regimes.astype(np.int8),
            "presumed_fugitive": record.presumed_fugitive,
            "level_doc": record.levels[:, 0].astype(np.int8),
            "level_vis": record.levels[:, 1].astype(np.int8),
            "level_pca": record.levels[:, 2].astype(np.int8),
            "lambda_doc": np.full(n, lam[0]),
            "lambda_vis": np.full(n, lam[1]),
            "lambda_pca": np.full(n, lam[2]),
            "origin": origin,
            "rule": np.full(n, "", dtype=object),
            "proposed": record.proposed.astype(np.int8),
            "action": record.actions.astype(np.int8),
            "reveal_week": record.reveal_week.astype(np.int32),
        })
        if self.level == "inspected_only":
            frame = frame[(frame["action"] != 0) | (frame["origin"] == "forced")]
        self._chunks.append(frame)

    def to_frame(self) -> pd.DataFrame:
        if not self._chunks:
            return pd.DataFrame(columns=list(COLUMNS))
        return pd.concat(self._chunks, ignore_index=True)

    def write(self, directory: Path) -> Optional[Path]:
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
