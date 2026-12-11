"""Contracts between layers (specification, section 4).

Agents may import this module and nothing else from crtsim. Equation numbers
refer to the document "Formulation du problème".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Protocol

import numpy as np


# --------------------------------------------------------------------------- #
# Ground truth (world -> env, world -> evaluation). Never given to agents.
# --------------------------------------------------------------------------- #
class WeekParams(NamedTuple):
    """Parameters of week w, indexed by latent type."""

    q: np.ndarray    # flow composition q_w(c)
    p: np.ndarray    # fraud probability p_w(c)
    mu: np.ndarray   # mean recovered amount given fraud, mu_w(c)


@dataclass(frozen=True)
class WeekBatch:
    """Declarations of one week and their hidden outcomes, eq. (S1)."""

    week: int
    types: np.ndarray          # latent type k_i
    features: dict             # observable attributes x_i, one array per column
    uniforms: np.ndarray       # U_i (common random numbers)
    multipliers: np.ndarray    # G_i
    fraud: np.ndarray          # y_i (bool)
    recovered: np.ndarray      # R_i (0 when y_i = 0)

    @property
    def size(self) -> int:
        return int(self.types.shape[0])


@dataclass(frozen=True)
class WeekRecord:
    """Complete account of a week, for evaluation and audit only."""

    week: int
    version: int               # profile version v(w)
    capacity: int              # K_w
    types: np.ndarray          # latent types k_t
    profiles: np.ndarray       # c_t
    budget_levels: np.ndarray  # b_t index in {0..B}
    actions: np.ndarray        # a_t actually applied
    forced: np.ndarray         # inspection requested with an empty budget
    fraud: np.ndarray          # y_t for every declaration
    recovered: np.ndarray      # R_t for every declaration
    rewards: np.ndarray        # r_t = a_t (y_t R_t - kappa), eq. (7)


# --------------------------------------------------------------------------- #
# What an agent sees
# --------------------------------------------------------------------------- #
class Observation(NamedTuple):
    """State s_t = (c_t, b_t), eq. (5)."""

    profile: int
    budget_level: int


class Feedback(NamedTuple):
    """End-of-week information, with selective labels, eq. (2)."""

    week: int
    profiles: np.ndarray       # c_t of every step of the week
    budget_levels: np.ndarray  # b_t
    actions: np.ndarray        # a_t
    rewards: np.ndarray        # r_t: 0 if released, revealed if inspected
    fraud: np.ndarray          # y_t if inspected, -1 otherwise
    arrivals: np.ndarray       # arrivals per profile (q_w is observable)


@dataclass(frozen=True)
class AgentContext:
    """Everything an agent may know before the first week."""

    n_profiles: int
    n_levels: int                 # B + 1
    beta: float                   # inspection budget
    kappa: float                  # inspection cost (known to customs)
    # Only for the informed agent used in tests: target inspection rate per
    # profile for a given week, computed by the runner from the ground truth.
    target_rates: Optional[Callable[[int], np.ndarray]] = None


# --------------------------------------------------------------------------- #
# Pluggable components
# --------------------------------------------------------------------------- #
class Agent(Protocol):
    name: str

    def reset(self, n_profiles: int, n_levels: int, rng: np.random.Generator) -> None: ...

    def act(self, obs: Observation) -> int: ...

    def end_of_week(self, feedback: Feedback) -> None: ...

    def policy_table(self) -> np.ndarray:
        """pi(a = 1 | c, b), shape (C, B + 1)."""
        ...

    def estimates(self) -> Optional[np.ndarray]:
        """Current estimate of p(c), or None. Used for the selection bias."""
        ...


class FraudProcess(Protocol):
    def params(self, week: int) -> WeekParams: ...

    def observe_inspections(self, week: int, rho: np.ndarray) -> None:
        """Inspection rate per latent type; no-op for exogenous fraud."""
        ...


class ProfileModel(Protocol):
    n_profiles: int

    def assign(self, batch: WeekBatch) -> np.ndarray:
        """c_i = g_v(x_i), eq. (3)."""
        ...

    def version(self, week: int) -> int: ...

    def mapping(self, version: int) -> np.ndarray:
        """sigma_v: old profile -> new profile."""
        ...
