"""Shared machinery of the v2 agents (formulation v2.4, eqs. 17 and 20-24).

- `Prices`: one Lagrange price per resource, eq. (17). The environment
  enforces capacities; the price rations them over the week. It rises when
  the agent wants more of a resource than the week offers.
- `DriftMonitor`: PSI alarm on the composition of the flow, eq. (21), plus a
  hit-rate trigger when a cell's irregularity rate leaves its interval.
- `CellEstimates`: fraud rate per cell from revealed results with a short
  memory, eq. (20), and the inverse-probability (Hajek) estimate from
  random controls only, eq. (23); expected reward per cell and channel, used
  as provisional reward for blue controls whose result is not known yet.
- `Adaptation`: the three mechanisms together, each switchable for the
  ablation: memory (gamma < 1), alarm, minimum exploration (eq. 22).

Agents import nothing from crtsim except `interfaces`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from crtsim.interfaces import B, J, R, REGIME_GREEN, REGIME_RED, USAGE, V, Feedback, Observation

CONTROLS = (B, J, R)


def legal_actions(obs: Observation) -> np.ndarray:
    """Channels allowed by law alone (eq. 1), from what the agent observes.

    The capacity part of the mask comes from the environment. Class 0 is the
    presumed fugitive, whose status prevails over automatic green.
    """
    if obs.regime == REGIME_RED:
        return np.array([False, False, False, True])
    if obs.regime == REGIME_GREEN and obs.importer_class != 0:
        return np.array([True, True, False, False])
    return np.ones(4, dtype=bool)


def psi(current: np.ndarray, reference: np.ndarray, floor: float = 1e-4) -> float:
    """Population stability index, eq. (21)."""
    q = np.maximum(np.asarray(current, dtype=float), floor)
    r = np.maximum(np.asarray(reference, dtype=float), floor)
    q, r = q / q.sum(), r / r.sum()
    return float(np.sum((q - r) * np.log(q / r)))


def hajek(y: np.ndarray, pi: np.ndarray, d: np.ndarray) -> float:
    """Inverse-probability estimate of a fraud rate from random controls,
    corrected for imperfect detection, eq. (23) in its ratio (Hajek) form.

    y: irregularity found (0/1); pi: selection probability; d: detection
    probability of the channel used.
    """
    w = 1.0 / np.asarray(pi, dtype=float)
    return float(np.sum(w * np.asarray(y, dtype=float) / np.asarray(d, dtype=float)) / np.sum(w))


# --------------------------------------------------------------------------- #
class Prices:
    """lambda_{w+1} = [lambda_w + eta (C_hat_w - beta_w)]_+, eq. (17).

    C_hat is the agent's demand for resource k (decisions whose preferred
    channel, by law only and before capacity, uses k) and beta what the week
    offered. The gap is taken relative to the capacity and clipped to [-1, 1],
    so that the price rises and falls at the same pace: measured as a share of
    all decisions, an excess demand of a scarce resource (PCA: 1 %) would push
    the price up a hundred times faster than a shortfall brings it down.
    """

    def __init__(self, eta: float, initial: float = 0.0, rule: str = "dual",
                 smoothing: float = 0.5) -> None:
        if rule not in ("dual", "subgradient"):
            raise ValueError(f"Unknown price rule: {rule}")
        self.eta, self.rule, self.smoothing = float(eta), rule, float(smoothing)
        self.value = np.full(3, float(initial))
        self.demand = np.zeros(3)
        self._obs: list = []
        self._scores: list[np.ndarray] = []
        self._legal: list[np.ndarray] = []

    def record_scores(self, obs, scores: np.ndarray, legal: np.ndarray) -> None:
        if self.rule == "dual":
            self._obs.append(obs)
            self._scores.append(np.asarray(scores, dtype=float))
            self._legal.append(np.asarray(legal, dtype=bool))

    def penalty(self) -> np.ndarray:
        """Price of each channel, sum_k lambda_k u_k(a)."""
        return USAGE @ self.value

    def record(self, preferred: int) -> None:
        self.demand += USAGE[preferred]

    def update(self, n_decisions: int, capacities, rescore=None) -> None:
        """`rescore(obs)`: the agent's scores after this week's learning. Pricing
        last week's declarations with the updated model removes a one-week lag."""
        if self.rule == "dual":
            if self._scores:
                scores = (np.vstack([rescore(o) for o in self._obs]) if rescore is not None
                          else np.vstack(self._scores))
                target = dual_prices(scores, np.vstack(self._legal), capacities)
                self.value = (1 - self.smoothing) * self.value + self.smoothing * target
            self._obs, self._scores, self._legal = [], [], []
            self.demand[:] = 0.0
            return
        if n_decisions > 0:
            cap = np.asarray(capacities, dtype=float)
            gap = np.clip((self.demand - cap) / np.maximum(cap, 1.0), -1.0, 1.0)
            self.value = np.maximum(0.0, self.value + self.eta * gap)
        self.demand[:] = 0.0


def dual_prices(scores: np.ndarray, legal: np.ndarray, capacities) -> np.ndarray:
    """Prices that clear last week's market: the dual values of the capacity
    constraints in max sum_i s_ia x_ia s.t. one channel each, the law, and
    sum_i u_k(a) x_ia <= K_k. Same programme as the oracle's (eq. 18), but on
    the agent's own estimates; scipy is called directly because agents may not
    import the evaluation layer."""
    from scipy import sparse
    from scipy.optimize import linprog

    m = scores.shape[0]
    if m == 0:
        return np.zeros(3)
    rows = np.repeat(np.arange(m), 4)
    a_eq = sparse.csr_matrix((np.ones(4 * m), (rows, np.arange(4 * m))), shape=(m, 4 * m))
    ub_r, ub_c = [], []
    for k in range(3):
        for a in range(4):
            if USAGE[a, k]:
                ub_r.append(np.full(m, k))
                ub_c.append(np.arange(m) * 4 + a)
    ub_r, ub_c = np.concatenate(ub_r), np.concatenate(ub_c)
    a_ub = sparse.csr_matrix((np.ones(ub_r.size), (ub_r, ub_c)), shape=(3, 4 * m))
    res = linprog(-np.asarray(scores, dtype=float).reshape(-1), A_ub=a_ub,
                  b_ub=np.asarray(capacities, dtype=float), A_eq=a_eq, b_eq=np.ones(m),
                  bounds=np.column_stack([np.zeros(4 * m), legal.reshape(-1).astype(float)]),
                  method="highs")
    if res.status != 0:
        return np.zeros(3)
    return np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=float))


class DriftMonitor:
    """Alarm when the flow's composition moves (eq. 21) or a cell's hit rate
    leaves its interval. The reference is rebuilt after each alarm."""

    def __init__(self, n_cells: int, threshold: float, reference_weeks: int,
                 min_reference: int, z: float = 3.0, min_controls: int = 30) -> None:
        self.n_cells = n_cells
        self.threshold, self.reference_weeks = float(threshold), int(reference_weeks)
        self.min_reference, self.z, self.min_controls = int(min_reference), float(z), int(min_controls)
        self.history: list[np.ndarray] = []
        self.last_psi = np.nan

    def composition_alarm(self, counts: np.ndarray) -> bool:
        counts = np.asarray(counts, dtype=float)
        alarm = False
        self.last_psi = np.nan
        if len(self.history) >= self.min_reference and counts.sum() > 0:
            ref = np.sum(self.history[-self.reference_weeks:], axis=0)
            self.last_psi = psi(counts, ref)
            alarm = self.last_psi > self.threshold
        self.history.append(counts)
        return alarm

    def hit_rate_alarm(self, window: list) -> bool:
        """Per cell, irregularities found over the last weeks against those the
        estimate held before these weeks predicted (normal approximation)."""
        if not window:
            return False
        n, hits, expected, var = (np.sum([w[k] for w in window], axis=0) for k in range(4))
        ok = (n >= self.min_controls) & (var > 0)
        if not ok.any():
            return False
        zval = (hits[ok] - expected[ok]) / np.sqrt(var[ok])
        return bool(np.any(np.abs(zval) > self.z))

    def reset_reference(self) -> None:
        self.history = []


class CellEstimates:
    """Discounted estimates per cell, eq. (20), with weights gamma^(w - w(i))."""

    def __init__(self, n_cells: int, prior_rate: float, prior_weight: float = 1.0) -> None:
        shape = (n_cells,)
        self.prior_rate, self.prior_weight = prior_rate, prior_weight
        self.naive_num, self.naive_den = np.zeros(shape), np.zeros(shape)
        self.ipw_num, self.ipw_den = np.zeros(shape), np.zeros(shape)
        self.reward_num, self.reward_den = np.zeros((n_cells, 4)), np.zeros((n_cells, 4))
        self.hit_num, self.hit_den = np.zeros((n_cells, 4)), np.zeros((n_cells, 4))

    def decay(self, gamma: float) -> None:
        for arr in (self.naive_num, self.naive_den, self.ipw_num, self.ipw_den,
                    self.reward_num, self.reward_den, self.hit_num, self.hit_den):
            arr *= gamma

    def add(self, cell: int, channel: int, irregular: bool, reward: float, detection: float,
            weight: float, explored: bool, pi: float) -> None:
        y = float(irregular)
        self.naive_num[cell] += weight * y / detection
        self.naive_den[cell] += weight
        if explored:
            self.ipw_num[cell] += weight * y / (pi * detection)
            self.ipw_den[cell] += weight / pi
        self.reward_num[cell, channel] += weight * reward
        self.reward_den[cell, channel] += weight
        if irregular:
            self.hit_num[cell, channel] += weight * reward
            self.hit_den[cell, channel] += weight

    def naive(self) -> np.ndarray:
        """Detection-corrected rate among all revealed controls (selection-biased)."""
        w0 = self.prior_weight
        return np.clip((self.naive_num + w0 * self.prior_rate) / (self.naive_den + w0), 0, 1)

    def ipw(self) -> np.ndarray:
        """Hajek estimate from random controls only; NaN where none yet."""
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(self.ipw_den > 0, self.ipw_num / self.ipw_den, np.nan)
        return np.clip(out, 0, 1)

    def hit_amount(self, cell: int, channel: int, prior: float = 1.0) -> float:
        """Mean amount recovered when the control finds an irregularity."""
        return float((self.hit_num[cell, channel] + prior) / (self.hit_den[cell, channel] + 1.0))

    def reward(self, cell: int, channel: int, default: float) -> float:
        den = self.reward_den[cell, channel]
        return float(self.reward_num[cell, channel] / den) if den > 1e-9 else default


# --------------------------------------------------------------------------- #
@dataclass
class AdaptationConfig:
    memory: bool = True
    alarm: bool = True
    exploration: bool = True
    gamma: float = 0.97            # weekly memory, eq. (20)
    gamma_alarm: float = 0.80      # shorter memory after an alarm
    alarm_weeks: int = 4           # how long an alarm's effects last
    psi_threshold: float = 0.10    # varsigma, eq. (21)
    hit_rate_trigger: bool = True  # also alarm when a cell's hit rate leaves its interval
    alarm_warmup_weeks: int = 8    # no alarm while the first estimates settle
    hit_rate_weeks: int = 4        # window of the hit-rate test
    hit_rate_z: float = 3.5
    hit_rate_min_controls: int = 20
    reference_weeks: int = 8
    min_reference: int = 4
    epsilon: float = 0.02          # share of each resource given to random controls, eq. (22)
    epsilon_alarm: float = 0.05
    price_rule: str = "dual"       # "dual": duals of last week's problem; "subgradient": eq. (17)
    price_smoothing: float = 0.5   # weight of the new duals
    price_eta: float = 0.05        # step of the subgradient rule, in reward units


class Adaptation:
    """Prices, memory, alarm and exploration shared by the v2 agents.

    Agents ask `choose` for a channel given their scores, then pass each week's
    feedback to `end_week`, which returns the revealed results of the agent's
    own decisions with their reward, age and exploration flag.
    """

    def __init__(self, cfg: AdaptationConfig, ctx, rng: np.random.Generator) -> None:
        self.cfg, self.ctx, self.rng = cfg, ctx, rng
        self.n_cells = ctx.n_profiles
        self.cost = np.asarray(ctx.kappa, dtype=float) + ctx.omega * np.asarray(ctx.tau_days, dtype=float)
        self.detection = np.asarray(ctx.detection_mean, dtype=float)
        doc, vis, pca = ctx.capacity_shares
        weights = np.array([0.0, pca, max(0.0, doc - vis), vis])          # V, B, J, R
        self.explore_weights = weights / weights.sum()
        self.explore_scale = doc + pca            # q = epsilon * (doc + pca) gives epsilon of each resource
        self.prices = Prices(cfg.price_eta, rule=cfg.price_rule, smoothing=cfg.price_smoothing)
        self.monitor = DriftMonitor(self.n_cells, cfg.psi_threshold, cfg.reference_weeks,
                                    cfg.min_reference, z=cfg.hit_rate_z,
                                    min_controls=cfg.hit_rate_min_controls)
        self._hit_window: list = []
        self.estimates = CellEstimates(self.n_cells, prior_rate=0.04)
        self.week = 0
        self.alarm_until = -1
        self.alarm_weeks: list[int] = []
        self.psi_trace: list[float] = []
        self._pending: dict[int, tuple] = {}     # id(obs) -> (obs, explored, pi)
        self._flow = np.zeros(self.n_cells)
        self.n_explored = 0
        self.week_explored: list[bool] = []
        self.week_counterfactual: list[int] = []   # agent's own choice for random controls, else -1
        self._price_inputs = (0, (0, 0, 0))

    # ------------------------------------------------------------------ #
    @property
    def alarm_active(self) -> bool:
        return self.cfg.alarm and self.week <= self.alarm_until

    def gamma(self) -> float:
        if not self.cfg.memory:
            return 1.0
        return self.cfg.gamma_alarm if self.alarm_active else self.cfg.gamma

    def explore_probability(self) -> float:
        if not self.cfg.exploration:
            return 0.0
        eps = self.cfg.epsilon_alarm if self.alarm_active else self.cfg.epsilon
        return min(1.0, eps * self.explore_scale)

    # ------------------------------------------------------------------ #
    def explore(self, obs: Observation) -> Optional[tuple[int, float]]:
        """Random control (eq. 22) with probability q; returns (channel, pi) or None."""
        q = self.explore_probability()
        if q <= 0:
            return None
        mask = np.asarray(obs.action_mask, dtype=bool)
        w = self.explore_weights * mask
        if w.sum() <= 0 or self.rng.random() >= q:
            return None
        a = int(self.rng.choice(4, p=w / w.sum()))
        return a, q

    def choose(self, obs: Observation, scores: np.ndarray) -> int:
        """Channel from the agent's scores (expected reward per channel).

        Random control with probability q; otherwise the best channel net of
        its price among those the law allows. If capacity has run out for it,
        the best admissible channel instead. The preferred channel is the
        demand that drives the prices.
        """
        self._flow[obs.profile] += 1
        explored = self.explore(obs)
        if explored is not None:
            a, pi = explored
            self.remember(obs, True, pi)
            self.n_explored += 1
            self.week_explored.append(True)
            # what the agent would have done: its direct cost is measured on it
            net = np.asarray(scores, dtype=float) - self.prices.penalty()
            mask = np.asarray(obs.action_mask, dtype=bool)
            self.week_counterfactual.append(int(np.argmax(np.where(mask, net, -np.inf))))
            return a
        self.week_counterfactual.append(-1)
        legal = legal_actions(obs)
        self.prices.record_scores(obs, scores, legal)
        net = np.asarray(scores, dtype=float) - self.prices.penalty()
        preferred = int(np.argmax(np.where(legal, net, -np.inf)))
        self.prices.record(preferred)
        mask = np.asarray(obs.action_mask, dtype=bool)
        a = preferred if mask[preferred] else int(np.argmax(np.where(mask, net, -np.inf)))
        self.remember(obs, False, 1.0)
        self.week_explored.append(False)
        return a

    def record_choice(self, obs: Observation, preferred: int, explored: Optional[tuple]) -> None:
        """For agents that choose themselves (PPO): log flow, demand and exploration."""
        self._flow[obs.profile] += 1
        self.prices.record_scores(obs, np.zeros(4), legal_actions(obs))
        if explored is not None:
            self.remember(obs, True, explored[1])
            self.n_explored += 1
        else:
            self.prices.record(preferred)
            self.remember(obs, False, 1.0)
        self.week_explored.append(explored is not None)
        self.week_counterfactual.append(-1)

    def remember(self, obs: Observation, explored: bool, pi: float) -> None:
        self._pending[id(obs)] = (obs, explored, pi)

    # ------------------------------------------------------------------ #
    def end_week(self, feedback: Feedback) -> list[tuple]:
        """Update prices, memory, alarm; return the agent's revealed results as
        (observation, channel, reward, irregular, age_weeks, explored)."""
        w = feedback.week
        self.week = w
        gamma = self.gamma()
        est = self.estimates
        est.decay(gamma)
        out = []
        prior = est.naive()                      # estimate before this week's results
        C = self.n_cells
        week_n, week_h, week_e, week_v = np.zeros(C), np.zeros(C), np.zeros(C), np.zeros(C)
        for rev in feedback.revealed:
            if rev.by_rule:
                continue
            key = id(rev.observation)
            obs, explored, pi = self._pending.pop(key, (rev.observation, False, 1.0))
            a = int(rev.channel)
            reward = float(rev.recovered) - float(self.cost[a])
            age = w - rev.decision_week
            est.add(obs.profile, a, rev.irregular, float(rev.recovered), self.detection[a],
                    gamma ** age, explored, pi)
            out.append((obs, a, reward, bool(rev.irregular), age, explored))
            if age == 0:
                e = float(np.clip(prior[obs.profile] * self.detection[a], 1e-4, 1 - 1e-4))
                c = obs.profile
                week_n[c] += 1
                week_h[c] += float(rev.irregular)
                week_e[c] += e
                week_v[c] += e * (1 - e)
        # green decisions never reveal anything: forget them now
        for obs, a in zip(feedback.observations, feedback.actions):
            if int(a) == V:
                self._pending.pop(id(obs), None)

        self._price_inputs = (len(feedback.observations), feedback.capacities)
        if self.cfg.alarm:
            alarm = self.monitor.composition_alarm(self._flow)
            if self.cfg.hit_rate_trigger:
                self._hit_window = (self._hit_window + [(week_n, week_h, week_e, week_v)])[
                    -self.cfg.hit_rate_weeks:]
                alarm = alarm or self.monitor.hit_rate_alarm(self._hit_window)
            if alarm and w > self.alarm_until and w >= self.cfg.alarm_warmup_weeks:
                self._hit_window = []
                self.alarm_weeks.append(w)
                self.alarm_until = w + self.cfg.alarm_weeks
                self.monitor.reset_reference()
        self.psi_trace.append(self.monitor.last_psi)
        self._flow[:] = 0.0
        self.week_explored = []
        self.week_counterfactual = []
        self.week = w + 1
        return out

    def update_prices(self, rescore=None) -> None:
        """Call after the agent's own learning step of the week."""
        n, caps = self._price_inputs
        self.prices.update(n, caps, rescore)

    def estimates_table(self) -> np.ndarray:
        """Rows: naive estimate (eq. 20) and IPW estimate (eq. 23), per cell."""
        return np.vstack([self.estimates.naive(), self.estimates.ipw()])
