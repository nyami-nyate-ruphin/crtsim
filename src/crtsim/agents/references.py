"""Reference policies of the proposal (spec v2.0, section 8).

- RuleTreeAgent: the "reconstructed channel rule". During a warm-up it follows
  the current SYDONIA channel; then a decision tree learnt on (attributes ->
  channel) replaces it. This is the same method that will reconstruct the
  DGDA rules from real data in article 3.
- XGBoostAgent: a classifier trained each week on the declarations whose
  control result is known. Capacities go to the highest predicted risks. It
  inherits the selection bias of its own past choices.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.interfaces import B, J, R, REGIME_GREEN, V, AgentContext, Feedback, Observation

# simulated SYDONIA channel index (red, yellow, blue, green) -> channel action
_SYDONIA_TO_ACTION = np.array([R, J, B, V])


def _vector(obs: Observation, with_channel: bool) -> np.ndarray:
    head = [obs.profile, obs.importer_class, obs.broker_class, obs.regime]
    feats = obs.features if with_channel else obs.features[:-1]
    return np.concatenate([np.asarray(head, dtype=float), feats])


class RuleTreeAgent:
    name = "rule_tree"

    def __init__(self, warmup_weeks: int = 8, max_depth: int = 6) -> None:
        self.warmup_weeks, self.max_depth = int(warmup_weeks), int(max_depth)

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        self.ctx, self.rng = ctx, rng
        self.week, self.tree = 0, None
        self.X, self.y = [], []

    def act(self, obs: Observation) -> int:
        current = int(_SYDONIA_TO_ACTION[int(obs.features[-1])])
        x = _vector(obs, with_channel=False)
        if self.tree is None:
            self.X.append(x)
            self.y.append(current)
            a = current
        else:
            a = int(self.tree.predict(x[None, :])[0])
        return a if obs.action_mask[a] else V

    def end_of_week(self, feedback: Feedback) -> None:
        self.week += 1
        if self.tree is None and self.week >= self.warmup_weeks and self.X:
            from sklearn.tree import DecisionTreeClassifier
            self.tree = DecisionTreeClassifier(max_depth=self.max_depth,
                                               random_state=int(self.rng.integers(2**31 - 1)))
            self.tree.fit(np.vstack(self.X), np.asarray(self.y))
            self.X, self.y = [], []

    def policy_table(self) -> Optional[np.ndarray]:
        return None

    def estimates(self) -> Optional[np.ndarray]:
        return None

    def alarms(self) -> list:
        return []


class XGBoostAgent:
    name = "xgboost"

    def __init__(self, min_labels: int = 100, n_estimators: int = 100, max_depth: int = 4,
                 learning_rate: float = 0.1) -> None:
        self.min_labels = int(min_labels)
        self.params = dict(n_estimators=int(n_estimators), max_depth=int(max_depth),
                           learning_rate=float(learning_rate))

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        self.ctx, self.rng = ctx, rng
        self.X, self.y = [], []
        self.booster = None
        self.scores: list[float] = []
        self.thresholds = None
        doc, vis, pca = ctx.capacity_shares
        self._cum = np.cumsum([vis, max(0.0, doc - vis), pca])

    def _score(self, x: np.ndarray) -> float:
        return float(self.booster.inplace_predict(x[None, :])[0])

    def act(self, obs: Observation) -> int:
        if self.booster is None or self.thresholds is None:
            u = self.rng.random()                       # cold start: random allocation
            a = R if u < self._cum[0] else J if u < self._cum[1] else B if u < self._cum[2] else V
            return a if obs.action_mask[a] else V
        s = self._score(_vector(obs, with_channel=True))
        self.scores.append(s)
        t_r, t_j, t_b = self.thresholds
        m = obs.action_mask
        if s >= t_r and m[R]:
            return R
        if s >= t_j and m[J]:
            return J
        if s >= t_j and obs.regime == REGIME_GREEN and m[B]:
            return B                                    # high risk in the green flow
        if s >= t_b and m[B]:
            return B
        return V

    def end_of_week(self, feedback: Feedback) -> None:
        for rev in feedback.revealed:
            self.X.append(_vector(rev.observation, with_channel=True))
            self.y.append(int(rev.irregular))
        y = np.asarray(self.y)
        if len(y) >= self.min_labels and 0 < y.sum() < len(y):
            from xgboost import XGBClassifier
            model = XGBClassifier(**self.params, n_jobs=1, tree_method="hist",
                                  random_state=int(self.rng.integers(2**31 - 1)), verbosity=0)
            model.fit(np.vstack(self.X), y)
            self.booster = model.get_booster()
        # thresholds from this week's decisions and next week's capacities
        n = max(1, len(feedback.observations))
        if self.booster is not None:
            scores = self.booster.inplace_predict(
                np.vstack([_vector(o, with_channel=True) for o in feedback.observations]))
            doc, vis, pca = feedback.capacities
            f_r = vis / n
            f_j = max(0, doc - vis) / n
            f_b = pca / n
            q = lambda f: float(np.quantile(scores, min(1.0, max(0.0, 1 - f))))
            self.thresholds = (q(f_r), q(f_r + f_j), q(f_r + f_j + f_b))
        self.scores = []

    def policy_table(self) -> Optional[np.ndarray]:
        return None

    def estimates(self) -> Optional[np.ndarray]:
        return None

    def alarms(self) -> list:
        return []
