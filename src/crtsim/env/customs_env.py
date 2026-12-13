"""Customs environment, v1: four channels, three capacities, operators (spec v2.0, 6).

Order of operations in a week:
    1. the batch arrives; HS rules classify each declaration (eq. 1);
    2. mandatory reds consume documentary and physical capacity first (eq. 3)
       and are processed without the agent;
    3. a reserve is set aside for presumed fugitives (eq. 10);
    4. the other declarations come one by one: state and action mask, the
       agent's channel, capacity use (eqs. 8-9, 11);
    5. at week end, yellow and red results are revealed; blue results enter
       the queue and come out `pca_delay_weeks` later; operator records are
       updated from revealed results only.

The world's truth for the week stays inside this object until results are due.
`GymCustomsEnv` (bottom) gives the standard Gymnasium view, with immediate
rewards (a relaxation of the delays, for external libraries and tests).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.env.capacities import WeeklyCapacities
from crtsim.env.label_queue import LabelQueue
from crtsim.env.legal_rules import legal_mask
from crtsim.env.registry import OperatorRegistry
from crtsim.interfaces import (
    B, J, R, REGIME_RED, V,
    Feedback, Observation, ProfileModel, Revealed, WeekBatch, WeekRecord,
)


class CustomsEnv:
    def __init__(self, profile_model: ProfileModel, capacities: WeeklyCapacities,
                 registry: OperatorRegistry, outcomes, tau_days, pca_delay: int) -> None:
        self.profile_model = profile_model
        self.capacities = capacities
        self.registry = registry
        self.outcomes = outcomes          # provides realise(batch, i, a), injected by the runner
        self.tau = np.asarray(tau_days, dtype=float)
        self.pca_delay = int(pca_delay)
        self.queue = LabelQueue()
        self.last_reward = 0.0
        self._batch: Optional[WeekBatch] = None

    # ------------------------------------------------------------------ #
    def begin_week(self, batch: WeekBatch) -> Optional[Observation]:
        self._batch = b = batch
        n, w = b.size, b.week
        self._profiles = self.profile_model.assign(b)
        reg = self.registry
        self._fugitive = np.array([reg.presumed_fugitive(int(m), w) for m in b.importers], dtype=bool)
        red = b.regimes == REGIME_RED
        self.capacities.start_week(n, int(red.sum()))

        self._actions = np.full(n, -1, dtype=np.int64)
        self._proposed = np.full(n, -1, dtype=np.int64)
        self._forced = np.zeros(n, dtype=bool)
        self._imp_class = np.zeros(n, dtype=np.int64)
        self._brk_class = np.zeros(n, dtype=np.int64)
        self._levels = np.zeros((n, 3), dtype=np.int64)
        self._detected = np.zeros(n, dtype=bool)
        self._recovered = np.zeros(n)
        self._rewards = np.zeros(n)
        self._reveal_week = np.full(n, -1, dtype=np.int64)
        self._obs_log: list[Observation] = []
        self._act_log: list[int] = []

        for i in np.flatnonzero(red):                                   # step 2
            obs = self._make_obs(int(i), legal_only=True)
            self._apply(int(i), R, obs, by_rule=True)

        self._decisions = np.flatnonzero(~red)
        self._pos = 0
        return self._observe()

    def _make_obs(self, i: int, legal_only: bool = False) -> Observation:
        b, w, reg = self._batch, self._batch.week, self.registry
        fug = bool(self._fugitive[i])
        mask = legal_mask(int(b.regimes[i]), fug)
        if not legal_only:
            mask = mask & self.capacities.mask(fug)
        imp_c = reg.importer_class(int(b.importers[i]), w)
        brk_c = reg.broker_class(int(b.brokers[i]))
        levels = self.capacities.level_indices()
        self._imp_class[i], self._brk_class[i] = imp_c, brk_c
        self._levels[i] = levels
        return Observation(int(self._profiles[i]), imp_c, brk_c, int(b.regimes[i]), levels,
                           tuple(bool(x) for x in mask), b.features[i])

    def _observe(self) -> Optional[Observation]:
        if self._pos >= len(self._decisions):
            return None
        if self._pos >= self.capacities.cfg.reserve_release * len(self._decisions):
            self.capacities.release_reserve()
        i = int(self._decisions[self._pos])
        self._current = (i, self._make_obs(i))
        return self._current[1]

    def _apply(self, i: int, action: int, obs: Observation, by_rule: bool) -> None:
        b, w = self._batch, self._batch.week
        if not by_rule:
            # mandatory reds were charged in start_week, whatever the capacity
            self.capacities.consume(action, bool(self._fugitive[i]))
        detected, recovered, reward = self.outcomes.realise(b, i, action)
        self._actions[i] = action
        self._detected[i] = detected
        self._recovered[i] = recovered
        self._rewards[i] = reward
        self.registry.record_declaration(int(b.importers[i]), int(b.brokers[i]), w)
        if action in (J, R):
            due = w
        elif action == B:
            due = w + self.pca_delay
        else:
            due = -1
        self._reveal_week[i] = due
        if due >= 0:
            rev = Revealed(decision_week=w, declaration_week=w, channel=action, irregular=detected,
                           fraud_type=int(b.fraud_type[i]) if detected else -1,
                           recovered=recovered, observation=obs, by_rule=by_rule)
            self.queue.push(due, (rev, int(b.importers[i]), int(b.brokers[i])))
        self.last_reward = reward

    def step(self, action: int) -> Optional[Observation]:
        if self._batch is None or self._pos >= len(self._decisions):
            raise RuntimeError("step() called outside an open week")
        a = int(action)
        if a not in (V, B, J, R):
            raise ValueError(f"Action must be 0..3, got {action!r}")
        i, obs = self._current
        self._proposed[i] = a
        if not obs.action_mask[a]:
            self._forced[i] = True
            a = V
        self._obs_log.append(obs)
        self._act_log.append(a)
        self._apply(i, a, obs, by_rule=False)
        self._pos += 1
        return self._observe()

    def end_week(self) -> tuple[Feedback, WeekRecord]:
        b = self._batch
        if b is None or self._pos < len(self._decisions):
            raise RuntimeError("end_week() called before every declaration was handled")
        w = b.week
        revealed = []
        for rev, importer, broker in self.queue.pop(w):
            self.registry.record_result(importer, broker, rev.irregular)
            revealed.append(rev)
        caps = self.capacities
        feedback = Feedback(week=w, observations=list(self._obs_log),
                            actions=np.asarray(self._act_log, dtype=np.int64), revealed=revealed,
                            capacities=tuple(int(x) for x in caps.agent_total), n_declarations=b.size)
        by_rule = b.regimes == REGIME_RED
        record = WeekRecord(
            week=w, capacities_total=tuple(int(x) for x in caps.total),
            capacities_agent=tuple(int(x) for x in caps.agent_total),
            overflow=tuple(int(x) for x in caps.overflow), batch=b,
            actions=self._actions.copy(), proposed=self._proposed.copy(), by_rule=by_rule,
            forced=self._forced.copy(), presumed_fugitive=self._fugitive.copy(),
            importer_class=self._imp_class.copy(), broker_class=self._brk_class.copy(),
            levels=self._levels.copy(), detected=self._detected.copy(),
            recovered_actual=self._recovered.copy(), rewards=self._rewards.copy(),
            release_days=self.tau[self._actions], reveal_week=self._reveal_week.copy(),
            reserve_used=tuple(int(x) for x in caps.reserve_used[:2]),
        )
        self._batch = None
        return feedback, record

    # helpers for the runner (oracle inputs; never passed to agents)
    def decision_indices(self) -> np.ndarray:
        return self._decisions.copy()

    def presumed_fugitive_flags(self) -> np.ndarray:
        return self._fugitive.copy()

    def current_index(self) -> int:
        return int(self._current[0])


# --------------------------------------------------------------------------- #
# Gymnasium wrapper
# --------------------------------------------------------------------------- #
try:
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
except ImportError:  # pragma: no cover
    _gym = None
    _spaces = None


class GymCustomsEnv(_gym.Env if _gym is not None else object):
    """One step per agent decision; observation (profile, importer class, broker
    class, regime, 3 capacity levels); action mask in `info["action_mask"]`;
    immediate realised reward (relaxes the delays)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg) -> None:
        if _gym is None:
            raise ImportError("gymnasium is required for GymCustomsEnv")
        self.cfg = cfg
        L = cfg.capacities.levels + 1
        self.observation_space = _spaces.MultiDiscrete([cfg.world.n_types, 4, 3, 3, L, L, L])
        self.action_space = _spaces.Discrete(4)
        self.records = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        from crtsim.env.factory import build_environment
        master = self.cfg.run.seed if seed is None else seed
        self.world, self.env = build_environment(self.cfg, master)
        self.week, self.records = 0, []
        obs = self.env.begin_week(self.world.week_batch(0))
        return self._encode(obs), {"week": 0, "action_mask": np.array(obs.action_mask)}

    @staticmethod
    def _encode(obs) -> np.ndarray:
        if obs is None:
            return np.zeros(7, dtype=np.int64)
        return np.array([obs.profile, obs.importer_class, obs.broker_class, obs.regime,
                         *obs.budget_levels], dtype=np.int64)

    def step(self, action):
        obs = self.env.step(int(action))
        reward = self.env.last_reward
        truncated = False
        while obs is None:
            _, record = self.env.end_week()
            self.records.append(record)
            self.week += 1
            if self.week >= self.cfg.simulation.weeks:
                truncated = True
                break
            obs = self.env.begin_week(self.world.week_batch(self.week))
        mask = np.array(obs.action_mask) if obs is not None else np.ones(4, dtype=bool)
        return self._encode(obs), reward, False, truncated, {"week": self.week, "action_mask": mask}
