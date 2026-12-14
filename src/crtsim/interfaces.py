"""Contracts between layers (specification v2.0, section 4).

Agents may import this module and nothing else from crtsim. Equation numbers
refer to the problem formulation v2.4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Protocol

import numpy as np

CHANNELS = ("V", "B", "J", "R")          # green, blue, yellow, red
V, B, J, R = 0, 1, 2, 3
RESOURCES = ("doc", "vis", "pca")
# u_k(a), eq. (2): resource use of each channel (rows V, B, J, R; columns doc, vis, pca)
USAGE = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=np.int64)

REGIME_GREEN, REGIME_RED, REGIME_DISCRETIONARY = 0, 1, 2
IMPORTER_CLASSES = ("presumed_fugitive", "occasional", "regular_compliant", "with_record")
BROKER_CLASSES = ("no_record", "compliant", "with_record")
HIDDEN_IMPORTER_TYPES = ("regular", "occasional", "fugitive")


# --------------------------------------------------------------------------- #
# Ground truth (world -> env, world -> evaluation). Never given to agents.
# --------------------------------------------------------------------------- #
class WeekParams(NamedTuple):
    q: np.ndarray    # flow composition over goods types
    p: np.ndarray    # base fraud probability per goods type
    mu: np.ndarray   # mean recovered amount given fraud


@dataclass(frozen=True)
class WeekBatch:
    """Declarations of one week and their hidden truth."""

    week: int
    types: np.ndarray            # goods type c_i (= profile in v1-v3)
    hs_groups: np.ndarray
    regimes: np.ndarray          # 0 green by rule, 1 red by rule, 2 discretionary
    importers: np.ndarray        # importer id (NIF)
    brokers: np.ndarray          # broker id (agrement)
    features: np.ndarray         # observable attributes, shape (n, n_features)
    feature_names: tuple
    # hidden truth
    importer_types: np.ndarray   # 0 regular, 1 occasional, 2 fugitive
    collusion: np.ndarray        # broker colludes on this declaration
    fraud: np.ndarray            # y_i
    fraud_type: np.ndarray       # theta_i
    recovered: np.ndarray        # R_i
    u_detect: np.ndarray         # V_i, eq. (S2)
    u_recover: np.ndarray        # W_i
    psi: np.ndarray              # recovery probability after release, by importer type
    gains: np.ndarray            # expected reward of each channel, shape (n, 4), eq. (12)
    fraud_prob: Optional[np.ndarray] = None   # true fraud probability (evaluation of estimates)

    @property
    def size(self) -> int:
        return int(self.types.shape[0])


# --------------------------------------------------------------------------- #
# What an agent sees
# --------------------------------------------------------------------------- #
class Observation(NamedTuple):
    """State s_t, eq. (8), plus the declaration's observable attributes."""

    profile: int
    importer_class: int
    broker_class: int
    regime: int
    budget_levels: tuple         # (doc, vis, pca) levels in {0..B}
    action_mask: tuple           # admissible channels (V, B, J, R), eq. (9)
    features: np.ndarray         # observable attributes of the declaration


class Revealed(NamedTuple):
    """A control result that becomes known, eq. (4)."""

    decision_week: int
    declaration_week: int
    channel: int
    irregular: bool              # an irregularity was found
    fraud_type: int              # theta if found, -1 otherwise
    recovered: float             # amount actually recovered
    observation: Observation     # state at decision time
    by_rule: bool                # mandatory red, not an agent decision


class Feedback(NamedTuple):
    week: int
    observations: list           # agent decisions of the week, in order
    actions: np.ndarray
    revealed: list               # results revealed this week, any decision week
    capacities: tuple            # agent's capacities this week after mandatory reds (doc, vis, pca)
    n_declarations: int


@dataclass(frozen=True)
class AgentContext:
    n_profiles: int
    n_levels: int
    n_features: int
    capacity_shares: tuple        # (doc, vis, pca) as shares of the weekly flow
    kappa: tuple                  # cost per channel
    tau_days: tuple               # release delay per channel
    omega: float
    detection_mean: tuple         # average detection per channel (V, B, J, R)
    # Test-only hook for the informed agent: the oracle's channel for the
    # declaration being decided. Set by the runner, None otherwise.
    oracle_action: Optional[Callable[[], int]] = None


@dataclass(frozen=True)
class WeekRecord:
    """Complete account of a week, for evaluation and audit only."""

    week: int
    capacities_total: tuple       # K_w per resource
    capacities_agent: tuple       # after mandatory reds
    overflow: tuple               # mandatory reds beyond capacity
    batch: WeekBatch
    actions: np.ndarray           # channel applied to every declaration
    proposed: np.ndarray          # channel proposed by the agent (-1 for rule decisions)
    by_rule: np.ndarray           # mandatory red
    forced: np.ndarray            # agent's choice was not admissible
    presumed_fugitive: np.ndarray
    importer_class: np.ndarray
    broker_class: np.ndarray
    levels: np.ndarray            # (n, 3) capacity levels seen at decision time
    detected: np.ndarray
    recovered_actual: np.ndarray  # amount actually recovered (after psi for blue)
    rewards: np.ndarray           # realised reward, eq. (11)
    release_days: np.ndarray
    reveal_week: np.ndarray       # week the result becomes known (-1: never)
    reserve_used: tuple           # reserved doc and vis capacity used by presumed fugitives


# --------------------------------------------------------------------------- #
# Pluggable components
# --------------------------------------------------------------------------- #
class Agent(Protocol):
    name: str

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None: ...

    def act(self, obs: Observation) -> int: ...

    def end_of_week(self, feedback: Feedback) -> None: ...

    def policy_table(self) -> Optional[np.ndarray]: ...

    def estimates(self) -> Optional[np.ndarray]: ...

    def alarms(self) -> list: ...

    # Optional (v2 agents): resource prices lambda used this week, and which of
    # this week's decisions were random controls (eq. 22). The runner reads
    # them with getattr, so v1 agents need not define them.
    # def prices(self) -> np.ndarray: ...
    # def explored_flags(self) -> np.ndarray: ...


class ProfileModel(Protocol):
    n_profiles: int

    def assign(self, batch: WeekBatch) -> np.ndarray: ...

    def version(self, week: int) -> int: ...

    def mapping(self, version: int) -> np.ndarray: ...
