"""Configuration: YAML files -> typed, validated, immutable dataclasses.

Principle P3 of the specification: no number lives in the code. Every run is
fully described by one resolved `Config`, which is saved next to its results.

Files are merged in this order: base.yaml, then a scenario file, then an agent
file, then dotted overrides such as {"budget.beta": 0.01}.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is malformed or inconsistent."""


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SimulationConfig:
    weeks: int = 104                    # W
    declarations_per_week: int = 1000   # N (or Poisson mean)
    poisson_volume: bool = False


@dataclass(frozen=True)
class WorldConfig:
    n_types: int = 8          # C* latent types (= profiles C in v0-v3)
    fraud_rate: float = 0.04  # F, Kim et al. (2023): 1.64%-8.16%
    alpha_phi: float = 0.5    # Dirichlet concentration of fraud across types
    alpha_q: float = 5.0      # Dirichlet concentration of the flow
    q_min: float = 0.01       # floor on q_w(c), required by H2
    mu_low: float = 0.5       # mean recovered amount ~ U(mu_low, mu_high),
    mu_high: float = 2.0      # then rescaled to mean 1
    sigma_r: float = 1.0      # log-normal dispersion of recovered amounts
    kappa: float = 0.02       # inspection cost (normalised units)
    reward: str = "revenue"   # "revenue" or "count" (R_i = 1)


@dataclass(frozen=True)
class FeatureConfig:
    n_hs_groups: int = 20
    n_origins: int = 12
    n_offices: int = 6
    n_modes: int = 4
    channel_noise: float = 1.0
    # Shares of the simulated ASYCUDA channels, by decreasing risk:
    # red, yellow, blue, green. Illustrative values.
    channel_shares: tuple = (0.10, 0.15, 0.05, 0.70)


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "S0"
    kind: str = "stationary"   # stationary | abrupt | periodic | drift | recurrent
    change_weeks: tuple = ()   # abrupt: rupture weeks; drift: start weeks
    period: int = 13           # periodic and recurrent scenarios
    drift_length: int = 26     # drift scenario
    delta: float = 0.5         # share of types whose fraud shares are exchanged, eq. (S2)
    delta_q: float = 0.0       # same for the flow composition q (0 = flow unchanged)


@dataclass(frozen=True)
class BudgetConfig:
    beta: float = 0.05   # share of the weekly batch that can be inspected
    levels: int = 10     # B, budget discretisation, eq. (5)


@dataclass(frozen=True)
class ProfileConfig:
    model: str = "fixed"     # "fixed" (v0-v3) | "clustering" (v4)
    refit_period: int = 13   # L, weeks between profile versions


@dataclass(frozen=True)
class AgentConfig:
    name: str = "random"
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    epsilon: float = 0.10      # recovery tolerance, as a share of J*
    smoothing: int = 4         # weeks averaged when testing recovery
    coverage_window: int = 4   # weeks


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "full"   # full | inspected_only | none


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    experiment: str = "default"
    results_dir: str = "results"
    overwrite: bool = False


@dataclass(frozen=True)
class Config:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    profiles: ProfileConfig = field(default_factory=ProfileConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    run: RunConfig = field(default_factory=RunConfig)


_SECTIONS = {f.name: f.type for f in fields(Config)}
_SECTION_CLASSES = {
    "simulation": SimulationConfig,
    "world": WorldConfig,
    "features": FeatureConfig,
    "scenario": ScenarioConfig,
    "budget": BudgetConfig,
    "profiles": ProfileConfig,
    "agent": AgentConfig,
    "evaluation": EvaluationConfig,
    "logging": LoggingConfig,
    "run": RunConfig,
}

# Keys excluded from the configuration hash: they change where results are
# written, not what is simulated.
_HASH_EXCLUDED = {("run", "results_dir"), ("run", "overwrite"), ("run", "experiment")}


# --------------------------------------------------------------------------- #
# Dict <-> Config
# --------------------------------------------------------------------------- #
def _build_section(name: str, values: Mapping[str, Any]):
    cls = _SECTION_CLASSES[name]
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ConfigError(f"Unknown key(s) in section '{name}': {sorted(unknown)}")
    kwargs = {}
    for key, value in values.items():
        default = getattr(cls(), key)
        if isinstance(default, tuple) and value is not None:
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: Mapping[str, Any]) -> Config:
    """Build and validate a Config from a (merged) dictionary."""
    unknown = set(data) - set(_SECTIONS)
    if unknown:
        raise ConfigError(f"Unknown section(s): {sorted(unknown)}")
    sections = {name: _build_section(name, data.get(name) or {}) for name in _SECTIONS}
    cfg = Config(**sections)
    validate(cfg)
    return cfg


def config_to_dict(cfg: Config) -> dict:
    """Plain, YAML-friendly dictionary (tuples become lists)."""

    def plain(obj):
        if isinstance(obj, dict):
            return {k: plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [plain(v) for v in obj]
        return obj

    return plain(asdict(cfg))


def config_hash(cfg: Config) -> str:
    """Short, stable fingerprint of what is simulated (seed included)."""
    data = config_to_dict(cfg)
    for section, key in _HASH_EXCLUDED:
        data[section].pop(key, None)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Loading and merging
# --------------------------------------------------------------------------- #
def deep_merge(base: dict, overlay: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(data: dict, overrides: Mapping[str, Any] | None) -> dict:
    """Apply dotted overrides, e.g. {"budget.beta": 0.01, "run.seed": 3}."""
    out = copy.deepcopy(data)
    for dotted, value in (overrides or {}).items():
        parts = dotted.split(".")
        if len(parts) != 2:
            raise ConfigError(f"Override '{dotted}' must look like 'section.key'")
        section, key = parts
        out.setdefault(section, {})
        if isinstance(value, str):
            value = yaml.safe_load(value)  # "0.01" -> 0.01, "[52]" -> [52]
        out[section][key] = value
    return out


def read_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_config(
    base: str | Path,
    overlays: tuple[str | Path, ...] | list = (),
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    data = read_yaml(base)
    for path in overlays:
        data = deep_merge(data, read_yaml(path))
    data = apply_overrides(data, overrides)
    return config_from_dict(data)


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
SCENARIO_KINDS = ("stationary", "abrupt", "periodic", "drift", "recurrent")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def validate(cfg: Config) -> None:
    s, w, f, sc, b = cfg.simulation, cfg.world, cfg.features, cfg.scenario, cfg.budget

    _check(s.weeks >= 1, "simulation.weeks must be >= 1")
    _check(s.declarations_per_week >= 1, "simulation.declarations_per_week must be >= 1")

    _check(w.n_types >= 2, "world.n_types must be >= 2")
    _check(0 < w.fraud_rate < 1, "world.fraud_rate must lie in (0, 1)")
    _check(w.alpha_phi > 0 and w.alpha_q > 0, "Dirichlet concentrations must be > 0")
    _check(0 < w.q_min * w.n_types < 1, "world.q_min * n_types must lie in (0, 1)")
    _check(0 < w.mu_low <= w.mu_high, "need 0 < mu_low <= mu_high")
    _check(w.sigma_r >= 0, "world.sigma_r must be >= 0")
    _check(w.kappa >= 0, "world.kappa must be >= 0")
    _check(w.reward in ("revenue", "count"), "world.reward must be 'revenue' or 'count'")

    _check(len(f.channel_shares) == 4, "features.channel_shares needs 4 values")
    _check(math.isclose(sum(f.channel_shares), 1.0, abs_tol=1e-9),
           "features.channel_shares must sum to 1")
    _check(min(f.n_hs_groups, f.n_origins, f.n_offices, f.n_modes) >= 1,
           "feature cardinalities must be >= 1")

    _check(sc.kind in SCENARIO_KINDS, f"scenario.kind must be one of {SCENARIO_KINDS}")
    _check(0 <= sc.delta <= 1 and 0 <= sc.delta_q <= 1, "scenario deltas must lie in [0, 1]")
    _check(all(0 < wk < s.weeks for wk in sc.change_weeks),
           "scenario.change_weeks must lie strictly inside the horizon")
    _check(list(sc.change_weeks) == sorted(set(sc.change_weeks)),
           "scenario.change_weeks must be strictly increasing")
    _check(sc.period >= 1 and sc.drift_length >= 1, "period and drift_length must be >= 1")
    if sc.kind in ("abrupt", "drift"):
        _check(len(sc.change_weeks) >= 1, f"scenario '{sc.kind}' needs change_weeks")

    _check(0 < b.beta <= 1, "budget.beta must lie in (0, 1]")
    _check(b.levels >= 1, "budget.levels must be >= 1")
    # K_w = floor(beta * N_w) must be >= 1 (spec, section 6). With Poisson
    # volumes we ask for a margin so that a low draw does not break a run.
    margin = 5 if s.poisson_volume else 1
    _check(math.floor(b.beta * s.declarations_per_week) >= margin,
           f"floor(beta * N) must be >= {margin}; increase N or beta")

    _check(cfg.profiles.model in ("fixed", "clustering"), "profiles.model: fixed | clustering")
    _check(cfg.profiles.refit_period >= 1, "profiles.refit_period must be >= 1")

    e = cfg.evaluation
    _check(e.epsilon >= 0 and e.smoothing >= 1 and e.coverage_window >= 1,
           "invalid evaluation settings")
    _check(cfg.logging.level in ("full", "inspected_only", "none"),
           "logging.level: full | inspected_only | none")
    _check(isinstance(cfg.run.seed, int) and cfg.run.seed >= 0, "run.seed must be an int >= 0")
