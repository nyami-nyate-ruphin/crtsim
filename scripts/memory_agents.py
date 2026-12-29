"""XGBoost-dual with the bandit's memory, for the equal-memory comparison (plan v2.2, amendment A1).

The bandit of v2.1 forgets: every week its statistics are multiplied by
gamma = 0.97 (0.80 for four weeks after an alarm) and each result is weighted
by gamma ** age. XGBoost-dual of v2.1 gives every past result the same weight.
This class gives XGBoost-dual the same weights, through `sample_weight` for
the classifier and through decay for the mean amounts, with the same alarm.
With memory and alarm off it reproduces XGBoost-dual exactly (checked by
`python scripts/memory_agents.py`). It lives outside the package so that the
code fingerprint of the v2.1 runs is unchanged.
"""

from __future__ import annotations

import numpy as np

from crtsim.agents import REGISTRY
from crtsim.agents import references as ref


class XGBoostMemoryAgent(ref.XGBoostAgent):
    def reset(self, ctx, rng):
        super().reset(ctx, rng)
        self.w: list[float] = []

    def end_of_week(self, feedback):
        week = feedback.week
        gamma = self.adapt.gamma()
        self.w = [gamma * v for v in self.w]
        self.m_num *= gamma
        self.m_den *= gamma
        for rev in feedback.revealed:
            if rev.by_rule and not self.rule_results:
                continue
            self.X.append(self._x(rev.observation))
            self.y.append(int(rev.irregular))
            self.ch.append(int(rev.channel))
            self.w.append(gamma ** (week - rev.decision_week))
        for obs, a, reward, irregular, age, _e in self.adapt.end_week(feedback):
            if irregular:
                f = int(obs.importer_class == 0)
                self.m_num[obs.profile, a, f] += gamma ** age * (reward + self.adapt.cost[a])
                self.m_den[obs.profile, a, f] += gamma ** age
        if self.ch:
            self.d_train = float(np.average(np.asarray(self.ctx.detection_mean)[self.ch], weights=self.w))
        y = np.asarray(self.y)
        if len(y) >= self.min_labels and 0 < y.sum() < len(y):
            from xgboost import XGBClassifier
            model = XGBClassifier(**self.params, n_jobs=1, tree_method="hist",
                                  random_state=int(self.rng.integers(2**31 - 1)), verbosity=0)
            # raw weights, as in the bandit: old results lose mass against the penalty (1 in both)
            model.fit(np.vstack(self.X), y, sample_weight=np.asarray(self.w))
            self.booster = model.get_booster()
        self._cache = {}
        self._fill_cache(feedback.observations)
        self.adapt.update_prices(self.dual_scores)

    def _fill_cache(self, observations):
        """Batch prediction for the price update; same values as one by one, faster."""
        if self.booster is None or not observations:
            return
        X = np.vstack([self._x(o) for o in observations])
        for obs, x, p in zip(observations, X, self.booster.inplace_predict(X)):
            f = int(obs.importer_class == 0)
            s = np.zeros(4)
            for a in (ref.B, ref.J, ref.R):
                amount = (self.m_num[obs.profile, a, f] + 1.0) / (self.m_den[obs.profile, a, f] + 1.0)
                s[a] = float(p) * self.ctx.detection_mean[a] / self.d_train * amount - self.adapt.cost[a]
            self._cache[tuple(x) + (f,)] = s


REGISTRY["xgboost_memory"] = XGBoostMemoryAgent


def check(seed: int = 1, weeks: int = 60) -> None:
    """Memory off: same decisions and regret as the v2.1 agent."""
    from pathlib import Path

    from crtsim.experiments.runner import simulate
    from crtsim.experiments.sweep import build_config
    root = Path(__file__).resolve().parents[1] / "configs"
    o = {"run.seed": seed, "simulation.weeks": weeks, "logging.level": "none"}
    old, *_ = simulate(build_config(root, "S2", "xgboost_dual", o))
    new, *_ = simulate(build_config(root, "S2", "xgboost_dual_memory", {
        **o, "agent.params.adaptation.memory": False, "agent.params.adaptation.alarm": False}))
    gap = float(np.abs(old.regret - new.regret).max())
    print("largest weekly difference in regret, memory off:", gap)
    assert gap < 1e-9


if __name__ == "__main__":
    check()
