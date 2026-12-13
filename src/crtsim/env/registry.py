"""Operator records kept by customs, eqs. (6)-(7) (spec v2.0, 3.2).

For each importer m and broker g: number of declarations, first week, number
of controls whose result is known, number of irregularities. Records only
contain what customs knows: declarations lodged and results already revealed.
The hidden truth about an operator stays in the world.

Importer classes (eq. 7 and below):
    0 presumed fugitive   age < alpha-bar and fewer than n-bar declarations
    3 with record         enough known controls and irregularity rate above threshold
    1 occasional          declaration rate below `occasional_rate`
    2 regular compliant   otherwise
Broker classes: 0 no record, 1 compliant, 2 with record.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import RegistryConfig


class _Book:
    def __init__(self, size: int) -> None:
        self.first_week = np.full(size, np.iinfo(np.int64).max, dtype=np.int64)
        self.n_decl = np.zeros(size, dtype=np.int64)
        self.n_controls = np.zeros(size, dtype=np.int64)
        self.n_irregular = np.zeros(size, dtype=np.int64)

    def grow(self, size: int) -> None:
        old = self.n_decl.shape[0]
        if size <= old:
            return
        new = max(size, 2 * old)
        for name, fill in (("first_week", np.iinfo(np.int64).max), ("n_decl", 0),
                           ("n_controls", 0), ("n_irregular", 0)):
            arr = getattr(self, name)
            ext = np.full(new, fill, dtype=np.int64)
            ext[:old] = arr
            setattr(self, name, ext)


class OperatorRegistry:
    def __init__(self, cfg: RegistryConfig, n_brokers: int, initial: dict | None = None) -> None:
        self.cfg = cfg
        n_imp = 0 if initial is None else initial["first_week"].shape[0]
        self.importers = _Book(max(n_imp, 16))
        self.brokers = _Book(n_brokers)
        if initial is not None:
            self.importers.first_week[:n_imp] = initial["first_week"]
            self.importers.n_decl[:n_imp] = initial["n_declarations"]
            # brokers' past volumes: sum of their clients' past declarations
            for col in range(initial["brokers"].shape[1]):
                b = initial["brokers"][:, col]
                ok = b >= 0
                share = initial["n_declarations"][ok] // np.maximum(1, (initial["brokers"][ok] >= 0).sum(axis=1))
                np.add.at(self.brokers.n_decl, b[ok], share)
            self.brokers.first_week[:] = np.minimum(self.brokers.first_week,
                                                    initial["first_week"].min())

    # ------------------------------------------------------------------ #
    def record_declaration(self, importer: int, broker: int, week: int) -> None:
        self.importers.grow(importer + 1)
        imp, brk = self.importers, self.brokers
        if imp.first_week[importer] > week:
            imp.first_week[importer] = week
        imp.n_decl[importer] += 1
        if brk.first_week[broker] > week:
            brk.first_week[broker] = week
        brk.n_decl[broker] += 1

    def record_result(self, importer: int, broker: int, irregular: bool) -> None:
        self.importers.grow(importer + 1)
        for book, idx in ((self.importers, importer), (self.brokers, broker)):
            book.n_controls[idx] += 1
            book.n_irregular[idx] += int(irregular)

    # ------------------------------------------------------------------ #
    def presumed_fugitive(self, importer: int, week: int) -> bool:
        """Eq. (7), on the record before this declaration."""
        self.importers.grow(importer + 1)
        imp = self.importers
        first = imp.first_week[importer]
        age = 0 if first > week else week - first
        return bool(age < self.cfg.fugitive_max_age and imp.n_decl[importer] < self.cfg.fugitive_max_declarations)

    def _flagged(self, book: _Book, idx: int) -> bool:
        k = book.n_controls[idx]
        return bool(k >= self.cfg.min_controls and book.n_irregular[idx] / k >= self.cfg.irregular_threshold)

    def importer_class(self, importer: int, week: int) -> int:
        if self.presumed_fugitive(importer, week):
            return 0
        if self._flagged(self.importers, importer):
            return 3
        imp = self.importers
        age = max(1, week - imp.first_week[importer] + 1)
        return 1 if imp.n_decl[importer] / age < self.cfg.occasional_rate else 2

    def broker_class(self, broker: int) -> int:
        if self.brokers.n_controls[broker] < self.cfg.min_controls:
            return 0
        return 2 if self._flagged(self.brokers, broker) else 1
