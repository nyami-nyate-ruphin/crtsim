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


def _context_vector(obs: Observation) -> np.ndarray:
    """The bandit's context only: profile, importer class, broker class,
    regime, SYDONIA channel (for comparisons with the same information)."""
    return np.array([obs.profile, obs.importer_class, obs.broker_class, obs.regime,
                     obs.features[-1]], dtype=float)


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
    """Options for fair comparisons (v2.1):

    allocation  "threshold": capacities go to the highest predicted risks by
                quantile thresholds (v1 reference); "dual": expected reward per
                channel (predicted hit rate x detection ratio x mean amount,
                minus cost) and the bandit's dual prices (eq. 17).
    features    "all": every observed attribute; "context": the bandit's
                context only (profile, classes, regime, SYDONIA channel).
    rule_results  also learn from mandatory reds' results (the bandit does not).
    adaptation  settings of the shared `Adaptation` used by the dual allocation
                (memory, alarm and random controls are off by default).
    """

    name = "xgboost"

    def __init__(self, min_labels: int = 100, n_estimators: int = 100, max_depth: int = 4,
                 learning_rate: float = 0.1, allocation: str = "threshold",
                 features: str = "all", rule_results: bool = True,
                 adaptation: Optional[dict] = None) -> None:
        if allocation not in ("threshold", "dual"):
            raise ValueError(f"Unknown allocation: {allocation}")
        if features not in ("all", "context"):
            raise ValueError(f"Unknown features: {features}")
        self.min_labels = int(min_labels)
        self.params = dict(n_estimators=int(n_estimators), max_depth=int(max_depth),
                           learning_rate=float(learning_rate))
        self.allocation, self.features, self.rule_results = allocation, features, bool(rule_results)
        cfg = {"memory": False, "alarm": False, "exploration": False}
        cfg.update(adaptation or {})
        self.adapt_cfg = cfg

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        self.ctx, self.rng = ctx, rng
        self.X, self.y, self.ch = [], [], []
        self.booster = None
        self.scores: list[float] = []
        self.thresholds = None
        doc, vis, pca = ctx.capacity_shares
        self._cum = np.cumsum([vis, max(0.0, doc - vis), pca])
        self.adapt = None
        if self.allocation == "dual":
            from crtsim.agents.adaptation import Adaptation, AdaptationConfig
            self.adapt = Adaptation(AdaptationConfig(**self.adapt_cfg), ctx, rng)
            P = ctx.n_profiles
            self.m_num, self.m_den = np.zeros((P, 4, 2)), np.zeros((P, 4, 2))
            self.d_train = float(np.mean(ctx.detection_mean[1:]))
            self._cache: dict = {}

    def _x(self, obs: Observation) -> np.ndarray:
        return _context_vector(obs) if self.features == "context" else _vector(obs, with_channel=True)

    def _score(self, x: np.ndarray) -> float:
        return float(self.booster.inplace_predict(x[None, :])[0])

    def dual_scores(self, obs: Observation) -> np.ndarray:
        """Expected reward per channel; same amount model as the bandit. Cached
        per state key: the attributes beyond the context enter the prediction
        only through the booster, so the key is the full feature vector."""
        x = self._x(obs)
        key = tuple(x) + (int(obs.importer_class == 0),)
        s = self._cache.get(key)
        if s is None:
            p = self._score(x) if self.booster is not None else 0.04 * self.d_train
            f = int(obs.importer_class == 0)
            s = np.zeros(4)
            for a in (B, J, R):
                amount = (self.m_num[obs.profile, a, f] + 1.0) / (self.m_den[obs.profile, a, f] + 1.0)
                s[a] = p * self.ctx.detection_mean[a] / self.d_train * amount - self.adapt.cost[a]
            self._cache[key] = s
        return s

    def act(self, obs: Observation) -> int:
        if self.adapt is not None:
            return self.adapt.choose(obs, self.dual_scores(obs))
        if self.booster is None or self.thresholds is None:
            u = self.rng.random()                       # cold start: random allocation
            a = R if u < self._cum[0] else J if u < self._cum[1] else B if u < self._cum[2] else V
            return a if obs.action_mask[a] else V
        s = self._score(self._x(obs))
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
            if rev.by_rule and not self.rule_results:
                continue
            self.X.append(self._x(rev.observation))
            self.y.append(int(rev.irregular))
            self.ch.append(int(rev.channel))
        if self.adapt is not None:
            for obs, a, reward, irregular, _age, _e in self.adapt.end_week(feedback):
                if irregular:
                    f = int(obs.importer_class == 0)
                    self.m_num[obs.profile, a, f] += reward + self.adapt.cost[a]
                    self.m_den[obs.profile, a, f] += 1.0
            if self.ch:
                self.d_train = float(np.mean(np.asarray(self.ctx.detection_mean)[self.ch]))
        y = np.asarray(self.y)
        if len(y) >= self.min_labels and 0 < y.sum() < len(y):
            from xgboost import XGBClassifier
            model = XGBClassifier(**self.params, n_jobs=1, tree_method="hist",
                                  random_state=int(self.rng.integers(2**31 - 1)), verbosity=0)
            model.fit(np.vstack(self.X), y)
            self.booster = model.get_booster()
        if self.adapt is not None:
            self._cache = {}
            self.adapt.update_prices(self.dual_scores)
            return
        # thresholds from this week's decisions and next week's capacities
        n = max(1, len(feedback.observations))
        if self.booster is not None:
            scores = self.booster.inplace_predict(
                np.vstack([self._x(o) for o in feedback.observations]))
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
        return self.adapt.estimates_table() if self.adapt is not None else None

    def alarms(self) -> list:
        return list(self.adapt.alarm_weeks) if self.adapt is not None else []

    # present only with the dual allocation (the runner reads them with getattr)
    def __getattr__(self, name):
        adapt = self.__dict__.get("adapt")
        if adapt is not None and name in ("prices", "explored_flags", "counterfactual_actions"):
            return {"prices": lambda: adapt.prices.value.copy(),
                    "explored_flags": lambda: np.asarray(adapt.week_explored, dtype=bool),
                    "counterfactual_actions": lambda: np.asarray(adapt.week_counterfactual,
                                                                 dtype=np.int64)}[name]
        raise AttributeError(name)
