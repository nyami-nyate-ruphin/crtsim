"""Configuration: YAML files -> typed, validated, immutable dataclasses.

Principle P3: no number lives in the code. Principle P7: every group of
parameters carries a source tag (see `SourcesConfig`), written to
sources.csv with each run.

Files are merged in this order: base.yaml, then a scenario file, then an agent
file, then dotted overrides such as {"capacities.vis": 0.04}.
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


SOURCE_TAGS = ("dgda_procedure", "dgda_staff", "wto_tfa", "proposal", "assumption")
CHANNELS = ("V", "B", "J", "R")           # green, blue, yellow, red
RESOURCES = ("doc", "vis", "pca")
FRAUD_TYPES = ("value", "tariff", "quantity", "origin")


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SimulationConfig:
    weeks: int = 104
    declarations_per_week: int = 1000     # IM4 declarations
    poisson_volume: bool = False


@dataclass(frozen=True)
class WorldConfig:
    n_types: int = 8            # latent goods types (= profiles in v1-v3)
    fraud_rate: float = 0.04    # F, overall share of fraudulent declarations
    alpha_phi: float = 0.5
    alpha_q: float = 5.0
    q_min: float = 0.01
    mu_low: float = 0.5
    mu_high: float = 2.0
    sigma_r: float = 1.0
    reward: str = "revenue"     # "revenue" or "count"
    theta_concentration: float = 1.0   # Dirichlet over fraud types, per goods type


@dataclass(frozen=True)
class FeatureConfig:
    n_hs_groups: int = 20
    n_origins: int = 12
    n_offices: int = 6
    n_modes: int = 4
    channel_noise: float = 1.0
    # Simulated SYDONIA selectivity among discretionary declarations,
    # by decreasing risk: red, yellow, blue, green.
    channel_shares: tuple = (0.05, 0.08, 0.01, 0.86)


@dataclass(frozen=True)
class RulesConfig:
    green_groups: tuple = (17, 18, 19)   # HS groups released to green by rule
    red_groups: tuple = (15, 16)         # HS groups sent to red by rule
    green_share: float = 0.15            # expected share of the flow in green groups
    red_share: float = 0.04              # expected share of the flow in red groups
    share_spread: float = 40.0           # Beta concentration around the shares, per goods type


@dataclass(frozen=True)
class OperatorsConfig:
    n_brokers: int = 40
    complicity_a: float = 0.5            # broker complicity ~ Beta(a, b)
    complicity_b: float = 8.0
    complicity_multiplier: float = 3.0   # fraud multiplier when the broker colludes
    initial_importers: int = 1500
    initial_shares: tuple = (0.4, 0.6, 0.0)   # regular, occasional, fugitive
    initial_max_age: int = 260                # weeks of history before week 0
    new_per_week: float = 20.0
    new_shares: tuple = (0.2, 0.5, 0.3)       # regular, occasional, fugitive
    fugitive_mean_life: float = 3.0           # weeks
    activity: tuple = (1.0, 0.1, 1.0)         # relative declaration rate by type
    risk: tuple = (0.6, 1.0, 3.0)             # fraud multiplier by type
    recovery: tuple = (0.9, 0.6, 0.0)         # psi: recovery after release, by type
    max_brokers_per_importer: int = 2


@dataclass(frozen=True)
class ChannelsConfig:
    kappa: tuple = (0.0, 0.02, 0.01, 0.03)    # cost of V, B, J, R (normalised units)
    tau_days: tuple = (0.0, 0.0, 1.0, 3.0)    # release delay of V, B, J, R
    omega: float = 0.002                      # cost of one day of release delay
    # Detection probability d(a, theta, zeta): channel -> four fraud types.
    detection_collusion: dict = field(default_factory=lambda: {
        "B": [0.7, 0.5, 0.4, 0.6], "J": [0.6, 0.3, 0.2, 0.5], "R": [0.8, 0.85, 0.9, 0.6]})
    detection_importer_only: dict = field(default_factory=lambda: {
        "B": [0.7, 0.5, 0.3, 0.6], "J": [0.35, 0.2, 0.15, 0.3], "R": [0.75, 0.85, 0.9, 0.5]})


@dataclass(frozen=True)
class CapacityConfig:
    doc: float = 0.12              # documentary checks, share of the weekly flow
    vis: float = 0.06              # physical examinations
    pca: float = 0.01              # post-clearance audits
    levels: int = 4                # B, discretisation of each remaining capacity
    fugitive_reserve: float = 0.05 # share of the agent's doc and vis capacity
    reserve_release: float = 0.75  # share of the week after which the reserve is released


@dataclass(frozen=True)
class RegistryConfig:
    fugitive_max_age: int = 8          # alpha-bar, weeks
    fugitive_max_declarations: int = 3 # n-bar
    occasional_rate: float = 0.5       # declarations per week below which an importer is occasional
    min_controls: int = 2              # known controls before a record counts
    irregular_threshold: float = 0.2   # irregularity rate that flags a record


@dataclass(frozen=True)
class LabelsConfig:
    pca_delay_weeks: int = 26          # delta_B


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "S0"
    kind: str = "stationary"
    change_weeks: tuple = ()
    period: int = 13
    drift_length: int = 26
    delta: float = 0.5
    delta_q: float = 0.0


@dataclass(frozen=True)
class ProfileConfig:
    model: str = "fixed"
    refit_period: int = 13


@dataclass(frozen=True)
class AgentConfig:
    name: str = "random"
    params: dict = field(default_factory=dict)
    label: str = ""                # variant name in the results path (ablations)


@dataclass(frozen=True)
class EvaluationConfig:
    epsilon: float = 0.05          # recovery tolerance, in points of the oracle value (eq. 19b)
    smoothing: int = 4             # s, weeks averaged when testing recovery
    reference_weeks: int = 8       # L, weeks before a rupture that set the agent's own level
    detection_window: int = 8      # weeks after a change within which an alarm counts as a detection
    coverage_window: int = 13


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "full"


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    experiment: str = "default"
    results_dir: str = "results"
    overwrite: bool = False


@dataclass(frozen=True)
class SourcesConfig:
    """Where each group of parameters comes from (principle P7)."""
    simulation: str = "assumption"
    world: str = "assumption"
    features: str = "assumption"
    rules: str = "dgda_staff"
    operators: str = "assumption"
    channels: str = "dgda_procedure"
    detection: str = "assumption"
    capacities: str = "assumption"
    registry: str = "proposal"
    labels: str = "dgda_procedure"
    exploration: str = "wto_tfa"


@dataclass(frozen=True)
class Config:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    operators: OperatorsConfig = field(default_factory=OperatorsConfig)
    channels: ChannelsConfig = field(default_factory=ChannelsConfig)
    capacities: CapacityConfig = field(default_factory=CapacityConfig)
    registry: RegistryConfig = field(default_factory=RegistryConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    profiles: ProfileConfig = field(default_factory=ProfileConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    run: RunConfig = field(default_factory=RunConfig)
    sources: SourcesConfig = field(default_factory=SourcesConfig)


_SECTION_CLASSES = {f.name: f.default_factory for f in fields(Config)}  # type: ignore[attr-defined]
_HASH_EXCLUDED = {("run", "results_dir"), ("run", "overwrite"), ("run", "experiment")}


# --------------------------------------------------------------------------- #
# Dict <-> Config
# --------------------------------------------------------------------------- #
def _build_section(name: str, values: Mapping[str, Any]):
    cls = _SECTION_CLASSES[name]
    defaults = cls()
    known = {f.name for f in fields(defaults)}
    unknown = set(values) - known
    if unknown:
        raise ConfigError(f"Unknown key(s) in section '{name}': {sorted(unknown)}")
    kwargs = {}
    for key, value in values.items():
        default = getattr(defaults, key)
        if isinstance(default, tuple) and value is not None:
            value = tuple(value)
        kwargs[key] = value
    return type(defaults)(**kwargs)


def config_from_dict(data: Mapping[str, Any]) -> Config:
    unknown = set(data) - set(_SECTION_CLASSES)
    if unknown:
        raise ConfigError(f"Unknown section(s): {sorted(unknown)}")
    sections = {name: _build_section(name, data.get(name) or {}) for name in _SECTION_CLASSES}
    cfg = Config(**sections)
    validate(cfg)
    return cfg


def config_to_dict(cfg: Config) -> dict:
    def plain(obj):
        if isinstance(obj, dict):
            return {k: plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [plain(v) for v in obj]
        return obj

    return plain(asdict(cfg))


def config_hash(cfg: Config) -> str:
    data = config_to_dict(cfg)
    for section, key in _HASH_EXCLUDED:
        data[section].pop(key, None)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def source_table(cfg: Config) -> list[dict]:
    """One row per parameter with its value and source tag (principle P7)."""
    tags = asdict(cfg.sources)
    rows = []
    for section in ("simulation", "world", "features", "rules", "operators", "channels",
                    "capacities", "registry", "labels"):
        for key, value in asdict(getattr(cfg, section)).items():
            tag = tags.get(section, "assumption")
            if section == "channels" and key.startswith("detection"):
                tag = tags["detection"]
            rows.append({"section": section, "parameter": key,
                         "value": json.dumps(value), "source": tag})
    return rows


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
    out = copy.deepcopy(data)
    for dotted, value in (overrides or {}).items():
        parts = dotted.split(".")
        if isinstance(value, str):
            value = yaml.safe_load(value)
        if len(parts) > 2 and parts[:2] == ["agent", "params"]:
            # agent parameters are free-form: allow agent.params.a.b.c
            node = out.setdefault("agent", {}).setdefault("params", {})
            for part in parts[2:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
            continue
        if len(parts) != 2:
            raise ConfigError(f"Override '{dotted}' must look like 'section.key' "
                              "(or agent.params.<path>)")
        section, key = parts
        out.setdefault(section, {})
        out[section][key] = value
    return out


def read_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_config(base, overlays=(), overrides=None) -> Config:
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


def _prob(x) -> bool:
    return 0.0 <= x <= 1.0


def validate(cfg: Config) -> None:
    s, w, f, r, o = cfg.simulation, cfg.world, cfg.features, cfg.rules, cfg.operators
    ch, cap, reg, sc = cfg.channels, cfg.capacities, cfg.registry, cfg.scenario

    _check(s.weeks >= 1 and s.declarations_per_week >= 10, "simulation: weeks >= 1, N >= 10")

    _check(w.n_types >= 2, "world.n_types must be >= 2")
    _check(0 < w.fraud_rate < 1, "world.fraud_rate must lie in (0, 1)")
    _check(w.alpha_phi > 0 and w.alpha_q > 0, "Dirichlet concentrations must be > 0")
    _check(0 < w.q_min * w.n_types < 1, "world.q_min * n_types must lie in (0, 1)")
    _check(0 < w.mu_low <= w.mu_high, "need 0 < mu_low <= mu_high")
    _check(w.reward in ("revenue", "count"), "world.reward must be 'revenue' or 'count'")

    _check(len(f.channel_shares) == 4 and math.isclose(sum(f.channel_shares), 1.0, abs_tol=1e-9),
           "features.channel_shares: 4 values summing to 1")

    groups = set(r.green_groups) | set(r.red_groups)
    _check(not (set(r.green_groups) & set(r.red_groups)), "rules: a group cannot be both green and red")
    _check(all(0 <= g < f.n_hs_groups for g in groups), "rules: group index out of range")
    _check(len(groups) < f.n_hs_groups, "rules: some HS groups must stay discretionary")
    _check(_prob(r.green_share) and _prob(r.red_share) and r.green_share + r.red_share < 0.9,
           "rules: green_share + red_share must stay below 0.9")
    _check(r.green_share == 0 or len(r.green_groups) > 0, "rules: green_share > 0 needs green groups")
    _check(r.red_share == 0 or len(r.red_groups) > 0, "rules: red_share > 0 needs red groups")

    _check(o.n_brokers >= 1 and o.initial_importers >= 1, "operators: need brokers and importers")
    for name in ("initial_shares", "new_shares"):
        vals = getattr(o, name)
        _check(len(vals) == 3 and math.isclose(sum(vals), 1.0, abs_tol=1e-9),
               f"operators.{name}: 3 shares summing to 1")
    for name in ("activity", "risk", "recovery"):
        _check(len(getattr(o, name)) == 3, f"operators.{name}: 3 values (regular, occasional, fugitive)")
    _check(all(_prob(x) for x in o.recovery), "operators.recovery must lie in [0, 1]")
    _check(o.fugitive_mean_life >= 1, "operators.fugitive_mean_life must be >= 1")
    _check(1 <= o.max_brokers_per_importer <= o.n_brokers, "operators.max_brokers_per_importer")

    _check(len(ch.kappa) == 4 and len(ch.tau_days) == 4, "channels: kappa and tau_days need 4 values")
    _check(ch.kappa[0] == 0 and ch.tau_days[0] == 0, "channels: green has no cost and no delay")
    for table in (ch.detection_collusion, ch.detection_importer_only):
        _check(set(table) == {"B", "J", "R"}, "detection tables need keys B, J, R")
        _check(all(len(v) == 4 and all(_prob(x) for x in v) for v in table.values()),
               "detection values: 4 probabilities per channel")

    for name in RESOURCES:
        _check(0 < getattr(cap, name) <= 1, f"capacities.{name} must lie in (0, 1]")
    _check(cap.vis <= cap.doc, "capacities: every physical examination also uses a documentary check")
    _check(cap.levels >= 1, "capacities.levels must be >= 1")
    _check(_prob(cap.fugitive_reserve) and _prob(cap.reserve_release), "capacities: reserve shares")
    for name in RESOURCES:
        _check(math.floor(getattr(cap, name) * s.declarations_per_week) >= 1,
               f"capacities.{name} * N must give at least one control per week")

    _check(reg.fugitive_max_age >= 1 and reg.fugitive_max_declarations >= 1, "registry thresholds")
    _check(cfg.labels.pca_delay_weeks >= 0, "labels.pca_delay_weeks must be >= 0")

    _check(sc.kind in SCENARIO_KINDS, f"scenario.kind must be one of {SCENARIO_KINDS}")
    _check(0 <= sc.delta <= 1 and 0 <= sc.delta_q <= 1, "scenario deltas must lie in [0, 1]")
    _check(all(0 < wk < s.weeks for wk in sc.change_weeks), "change_weeks inside the horizon")
    _check(list(sc.change_weeks) == sorted(set(sc.change_weeks)), "change_weeks increasing")
    if sc.kind in ("abrupt", "drift"):
        _check(len(sc.change_weeks) >= 1, f"scenario '{sc.kind}' needs change_weeks")

    _check(cfg.profiles.model in ("fixed", "clustering"), "profiles.model: fixed | clustering")
    e = cfg.evaluation
    _check(e.epsilon >= 0 and e.smoothing >= 1 and e.reference_weeks >= 1
           and e.coverage_window >= 1, "evaluation settings")
    _check(cfg.logging.level in ("full", "inspected_only", "none"), "logging.level")
    _check(isinstance(cfg.run.seed, int) and cfg.run.seed >= 0, "run.seed must be an int >= 0")
    for key, tag in asdict(cfg.sources).items():
        _check(tag in SOURCE_TAGS, f"sources.{key}: unknown tag '{tag}' (use one of {SOURCE_TAGS})")
