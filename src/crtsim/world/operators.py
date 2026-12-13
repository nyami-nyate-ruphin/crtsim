"""Importers and customs brokers (formulation v2.4, sections 1-2; spec v2.0, 5.2).

Only a licensed broker can lodge a declaration, on behalf of an importer who
pays for it. Brokers are a fixed population with a hidden propensity to
collude. Importers come in three hidden types:

    0 regular     declares often, for the whole horizon
    1 occasional  declares rarely
    2 fugitive    a few declarations over a few weeks, then disappears

Customs only sees identities (tax number, broker licence) and what it has
accumulated about them; the hidden types stay here, in the world.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import OperatorsConfig

REGULAR, OCCASIONAL, FUGITIVE = 0, 1, 2


class OperatorPopulation:
    def __init__(self, cfg: OperatorsConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        nb = cfg.n_brokers
        self.broker_collusion = rng.beta(cfg.complicity_a, cfg.complicity_b, nb)
        self.broker_weight = rng.dirichlet(np.ones(nb) * 2.0)

        n0 = cfg.initial_importers
        types = rng.choice(3, size=n0, p=cfg.initial_shares)
        ages = rng.integers(1, cfg.initial_max_age + 1, size=n0)
        self.importer_type = types.astype(np.int8)
        self.birth = (-ages).astype(np.int64)                 # first declaration week
        self.death = np.full(n0, np.iinfo(np.int64).max)      # last active week
        fug = types == FUGITIVE
        self.death[fug] = self.birth[fug] + self._lifetimes(int(fug.sum()))
        self.brokers = self._assign_brokers(n0)
        self._current_week = -1

    # ------------------------------------------------------------------ #
    def _lifetimes(self, n: int) -> np.ndarray:
        return self.rng.geometric(1.0 / self.cfg.fugitive_mean_life, size=n)

    def _assign_brokers(self, n: int) -> np.ndarray:
        k = self.cfg.max_brokers_per_importer
        out = np.full((n, k), -1, dtype=np.int64)
        counts = self.rng.integers(1, k + 1, size=n)
        for i in range(n):
            out[i, : counts[i]] = self.rng.choice(
                self.cfg.n_brokers, size=counts[i], replace=False, p=self.broker_weight)
        return out

    @property
    def n_importers(self) -> int:
        return int(self.importer_type.shape[0])

    def initial_history(self, declarations_per_week: int) -> dict:
        """Observable history before week 0: first week and number of declarations.

        Customs keeps these records; they are not hidden information. Past
        volumes follow the same activity weights as the simulated weeks.
        """
        weight = np.asarray(self.cfg.activity)[self.importer_type]
        per_unit = declarations_per_week / weight[self.active(0)].sum()
        age = -self.birth
        n_decl = np.maximum(1, np.round(weight * per_unit * age)).astype(np.int64)
        return {"first_week": self.birth.copy(), "n_declarations": n_decl,
                "brokers": self.brokers.copy()}

    def start_week(self, week: int) -> None:
        """New importers enter; called once per week, in order."""
        if week <= self._current_week:
            return
        self._current_week = week
        cfg = self.cfg
        n_new = int(self.rng.poisson(cfg.new_per_week))
        if n_new == 0:
            return
        types = self.rng.choice(3, size=n_new, p=cfg.new_shares).astype(np.int8)
        birth = np.full(n_new, week, dtype=np.int64)
        death = np.full(n_new, np.iinfo(np.int64).max)
        fug = types == FUGITIVE
        death[fug] = week + self._lifetimes(int(fug.sum())) - 1
        self.importer_type = np.concatenate([self.importer_type, types])
        self.birth = np.concatenate([self.birth, birth])
        self.death = np.concatenate([self.death, death])
        self.brokers = np.vstack([self.brokers, self._assign_brokers(n_new)])

    def active(self, week: int) -> np.ndarray:
        return (self.birth <= week) & (self.death >= week)

    def sample(self, week: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Importer and broker of n declarations (arrivals stream)."""
        active = np.flatnonzero(self.active(week))
        weight = np.asarray(self.cfg.activity)[self.importer_type[active]]
        importers = rng.choice(active, size=n, p=weight / weight.sum())
        options = self.brokers[importers]
        n_opts = (options >= 0).sum(axis=1)
        pick = (rng.random(n) * n_opts).astype(np.int64)
        brokers = options[np.arange(n), pick]
        return importers, brokers
