"""World facade: the only object that holds the ground truth (spec v2.0, 5)."""

from __future__ import annotations

import numpy as np

from crtsim.config import Config
from crtsim.interfaces import WeekBatch, WeekParams
from crtsim.world.fraud_exogenous import ExogenousFraud
from crtsim.world.generator import FEATURE_NAMES, DeclarationGenerator
from crtsim.world.operators import OperatorPopulation
from crtsim.world.outcomes import OutcomeModel


class World:
    def __init__(self, cfg: Config, streams: dict[str, np.random.Generator]) -> None:
        self.cfg = cfg
        self.streams = streams
        w = cfg.world
        # Order of draws on the "design" stream is fixed: fraud, generator, fraud types.
        self.fraud = ExogenousFraud(w, cfg.scenario, cfg.simulation.weeks,
                                    streams["design"], streams["regimes"])
        self.generator = DeclarationGenerator(cfg.features, cfg.rules, w.n_types, streams["design"])
        theta_probs = streams["design"].dirichlet(np.full(4, w.theta_concentration), size=w.n_types)
        self.operators = OperatorPopulation(cfg.operators, streams["operators"])
        self.outcomes = OutcomeModel(cfg.operators, cfg.channels, theta_probs,
                                     self._normaliser(), w.reward, w.sigma_r)

    def _normaliser(self) -> float:
        """k in (S1): keeps the overall fraud rate close to F at week 0."""
        ops, pop = self.cfg.operators, self.operators
        active = pop.active(0)
        weight = np.asarray(ops.activity)[pop.importer_type[active]]
        risk = np.asarray(ops.risk)[pop.importer_type[active]]
        mean_risk = float((weight * risk).sum() / weight.sum())
        mean_coll = float((pop.broker_weight * pop.broker_collusion).sum())
        return 1.0 / (mean_risk * (1 + mean_coll * (ops.complicity_multiplier - 1)))

    @property
    def n_types(self) -> int:
        return self.cfg.world.n_types

    @property
    def change_weeks(self) -> list[int]:
        return list(self.fraud.change_weeks)

    def params(self, week: int) -> WeekParams:
        par = self.fraud.params(week)
        if self.cfg.world.reward == "count":
            par = WeekParams(q=par.q, p=par.p, mu=np.ones_like(par.mu))
        return par

    def initial_history(self) -> dict:
        return self.operators.initial_history(self.cfg.simulation.declarations_per_week)

    def week_batch(self, week: int) -> WeekBatch:
        sim, s = self.cfg.simulation, self.streams
        self.operators.start_week(week)
        params = self.params(week)
        n = int(s["arrivals"].poisson(sim.declarations_per_week)) if sim.poisson_volume \
            else sim.declarations_per_week
        types = self.generator.sample_types(params, n, s["arrivals"])
        importers, brokers = self.operators.sample(week, n, s["arrivals"])
        hs = self.generator.sample_hs_groups(types, s["features"])
        regimes = self.generator.regimes(hs)
        imp_types = self.operators.importer_type[importers].astype(np.int64)
        coll_prob = self.operators.broker_collusion[brokers]
        out = self.outcomes.draw(params.p, params.mu, types, imp_types, coll_prob, s["outcomes"])
        seniority = (week - self.operators.birth[importers]).astype(float)
        features = self.generator.sample_features(types, hs, regimes, seniority,
                                                  out["risk_score"], s["features"])
        return WeekBatch(
            week=week, types=types, hs_groups=hs, regimes=regimes, importers=importers,
            brokers=brokers, features=features, feature_names=FEATURE_NAMES,
            importer_types=imp_types, collusion=out["collusion"], fraud=out["fraud"],
            fraud_type=out["fraud_type"], recovered=out["recovered"], u_detect=out["u_detect"],
            u_recover=out["u_recover"], psi=out["psi"], gains=out["gains"],
            fraud_prob=out["risk_score"],
        )

    def observe_inspections(self, week: int, rates) -> None:
        self.fraud.observe_inspections(week, rates)

    def variation_budget(self) -> tuple[float, float, float]:
        return self.fraud.variation_budget()

    def trajectories(self) -> dict[str, np.ndarray]:
        f = self.fraud
        mu = np.ones_like(f.mu) if self.cfg.world.reward == "count" else f.mu
        return {"q": f.q, "phi": f.phi, "p": f.p, "mu": mu}
