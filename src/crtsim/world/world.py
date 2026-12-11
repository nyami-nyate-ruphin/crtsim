"""World facade: assembles fraud process, generator and outcomes.

This is the only object that holds the ground truth. The runner gives its
weekly batches to the environment and its parameters to the evaluation.
"""

from __future__ import annotations

import numpy as np

from crtsim.config import Config
from crtsim.interfaces import WeekBatch, WeekParams
from crtsim.world.fraud_exogenous import ExogenousFraud
from crtsim.world.generator import DeclarationGenerator
from crtsim.world.outcomes import draw_outcomes


class World:
    def __init__(self, cfg: Config, streams: dict[str, np.random.Generator]) -> None:
        self.cfg = cfg
        self.streams = streams
        # Order of draws on the "design" stream is fixed: fraud, then generator.
        self.fraud = ExogenousFraud(
            cfg.world, cfg.scenario, cfg.simulation.weeks, streams["design"], streams["regimes"]
        )
        self.generator = DeclarationGenerator(cfg.features, cfg.world.n_types, streams["design"])

    @property
    def n_types(self) -> int:
        return self.cfg.world.n_types

    @property
    def change_weeks(self) -> list[int]:
        return list(self.fraud.change_weeks)

    def params(self, week: int) -> WeekParams:
        par = self.fraud.params(week)
        if self.cfg.world.reward == "count":      # E[R | y = 1] = 1
            par = WeekParams(q=par.q, p=par.p, mu=np.ones_like(par.mu))
        return par

    def week_batch(self, week: int) -> WeekBatch:
        sim, s = self.cfg.simulation, self.streams
        params = self.params(week)
        if sim.poisson_volume:
            n = int(s["arrivals"].poisson(sim.declarations_per_week))
        else:
            n = sim.declarations_per_week
        types = self.generator.sample_types(params, n, s["arrivals"])
        features = self.generator.sample_features(types, params, s["features"])
        uniforms, mult, fraud, recovered = draw_outcomes(
            types, params, self.cfg.world.sigma_r, self.cfg.world.reward, s["outcomes"]
        )
        return WeekBatch(week, types, features, uniforms, mult, fraud, recovered)

    def observe_inspections(self, week: int, rho: np.ndarray) -> None:
        self.fraud.observe_inspections(week, rho)

    def variation_budget(self) -> tuple[float, float, float]:
        return self.fraud.variation_budget()

    def trajectories(self) -> dict[str, np.ndarray]:
        f = self.fraud
        mu = np.ones_like(f.mu) if self.cfg.world.reward == "count" else f.mu
        return {"q": f.q, "phi": f.phi, "p": f.p, "mu": mu}
