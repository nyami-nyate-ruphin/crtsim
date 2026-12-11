"""Customs environment: what customs sees and does (eqs. (1)-(7)).

One decision step t handles one declaration. The week is the unit of
feedback: by hypothesis H4, inspection results are known at the end of the
week. `CustomsEnv` therefore exposes

    begin_week(batch) -> first Observation
    step(action)      -> next Observation, or None when the week is over
    end_week()        -> (Feedback for the agent, WeekRecord for evaluation)

The hidden outcomes stay inside the environment until `end_week`, and the
agent only receives the selective labels of eq. (2).

`GymCustomsEnv` (bottom of the file) offers the standard Gymnasium API for
external libraries and tests. It returns rewards immediately, which relaxes
H4; thesis experiments use the weekly interface.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.env.budget import WeeklyBudget
from crtsim.interfaces import Feedback, Observation, ProfileModel, WeekBatch, WeekRecord


class CustomsEnv:
    def __init__(self, profile_model: ProfileModel, budget: WeeklyBudget, kappa: float) -> None:
        self.profile_model = profile_model
        self.budget = budget
        self.kappa = kappa
        self.n_profiles = profile_model.n_profiles
        self.n_levels = budget.levels + 1
        self._batch: Optional[WeekBatch] = None
        self._t = 0
        self.last_reward = 0.0   # immediate reward, read only by GymCustomsEnv

    # ------------------------------------------------------------------ #
    def begin_week(self, batch: WeekBatch) -> Optional[Observation]:
        self._batch = batch
        n = batch.size
        self._profiles = self.profile_model.assign(batch)
        self._version = self.profile_model.version(batch.week)
        self._capacity = self.budget.start_week(n)
        self._actions = np.zeros(n, dtype=np.int8)
        self._forced = np.zeros(n, dtype=bool)
        self._levels = np.zeros(n, dtype=np.int64)
        self._rewards = np.zeros(n, dtype=float)
        self._t = 0
        return self._observe()

    def _observe(self) -> Optional[Observation]:
        if self._t >= self._batch.size:
            return None
        level = self.budget.level()
        self._levels[self._t] = level
        return Observation(int(self._profiles[self._t]), int(level))

    def step(self, action: int) -> Optional[Observation]:
        if self._batch is None or self._t >= self._batch.size:
            raise RuntimeError("step() called outside an open week")
        a = int(action)
        if a not in (0, 1):
            raise ValueError(f"Action must be 0 or 1, got {action!r}")
        t = self._t
        if a == 1 and not self.budget.can_inspect():
            # Strict budget, eq. (1): the declaration is released.
            a = 0
            self._forced[t] = True
        reward = 0.0
        if a == 1:
            self.budget.consume()
            reward = float(self._batch.recovered[t]) - self.kappa   # eq. (7)
        self._actions[t] = a
        self._rewards[t] = reward
        self.last_reward = reward
        self._t += 1
        return self._observe()

    def end_week(self) -> tuple[Feedback, WeekRecord]:
        b = self._batch
        if b is None or self._t < b.size:
            raise RuntimeError("end_week() called before every declaration was handled")
        inspected = self._actions == 1
        fraud_seen = np.where(inspected, b.fraud.astype(np.int8), np.int8(-1))   # eq. (2)
        feedback = Feedback(
            week=b.week,
            profiles=self._profiles.copy(),
            budget_levels=self._levels.copy(),
            actions=self._actions.copy(),
            rewards=self._rewards.copy(),
            fraud=fraud_seen,
            arrivals=np.bincount(self._profiles, minlength=self.n_profiles),
        )
        record = WeekRecord(
            week=b.week,
            version=self._version,
            capacity=self._capacity,
            types=b.types,
            profiles=self._profiles,
            budget_levels=self._levels,
            actions=self._actions,
            forced=self._forced,
            fraud=b.fraud,
            recovered=b.recovered,
            rewards=self._rewards,
        )
        self._batch = None
        return feedback, record


# --------------------------------------------------------------------------- #
# Gymnasium wrapper
# --------------------------------------------------------------------------- #
try:  # Gymnasium is optional for the core simulator
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
except ImportError:  # pragma: no cover
    _gym = None
    _spaces = None


class GymCustomsEnv(_gym.Env if _gym is not None else object):
    """Standard Gymnasium view: one step per declaration, W weeks per episode.

    Observation: MultiDiscrete([C, B + 1]) = (profile, budget level).
    Action: Discrete(2). Reward: r_t, returned immediately (relaxes H4).
    The episode is truncated after the last week of the configuration.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg) -> None:
        if _gym is None:
            raise ImportError("gymnasium is required for GymCustomsEnv")
        self.cfg = cfg
        n_profiles = cfg.world.n_types
        self.observation_space = _spaces.MultiDiscrete([n_profiles, cfg.budget.levels + 1])
        self.action_space = _spaces.Discrete(2)
        self.records: list[WeekRecord] = []

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        from crtsim.profiles import make_profile_model
        from crtsim.seeding import make_streams
        from crtsim.world import World

        master = self.cfg.run.seed if seed is None else seed
        self.world = World(self.cfg, make_streams(master))
        self.env = CustomsEnv(
            make_profile_model(self.cfg.profiles, self.cfg.world.n_types),
            WeeklyBudget(self.cfg.budget.beta, self.cfg.budget.levels),
            self.cfg.world.kappa,
        )
        self.week = 0
        self.records = []
        obs = self.env.begin_week(self.world.week_batch(0))
        return self._encode(obs), {"week": 0}

    @staticmethod
    def _encode(obs: Optional[Observation]) -> np.ndarray:
        if obs is None:
            return np.zeros(2, dtype=np.int64)
        return np.array([obs.profile, obs.budget_level], dtype=np.int64)

    def step(self, action):
        obs = self.env.step(int(action))
        reward = self.env.last_reward
        truncated = False
        if obs is None:
            _, record = self.env.end_week()
            self.records.append(record)
            self.week += 1
            if self.week >= self.cfg.simulation.weeks:
                truncated = True
            else:
                obs = self.env.begin_week(self.world.week_batch(self.week))
        return self._encode(obs), reward, False, truncated, {"week": self.week}
