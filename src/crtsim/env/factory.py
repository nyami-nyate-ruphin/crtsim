"""Assemble a world and its customs environment from a configuration."""

from __future__ import annotations

from crtsim.config import Config
from crtsim.env.capacities import WeeklyCapacities
from crtsim.env.customs_env import CustomsEnv
from crtsim.env.registry import OperatorRegistry
from crtsim.profiles import make_profile_model
from crtsim.seeding import make_streams
from crtsim.world import World


def build_environment(cfg: Config, seed: int | None = None, streams=None):
    """Return (world, env) sharing one set of random streams."""
    streams = streams if streams is not None else make_streams(cfg.run.seed if seed is None else seed)
    world = World(cfg, streams)
    registry = OperatorRegistry(cfg.registry, cfg.operators.n_brokers, world.initial_history())
    env = CustomsEnv(
        make_profile_model(cfg.profiles, cfg.world.n_types),
        WeeklyCapacities(cfg.capacities),
        registry,
        world.outcomes,
        cfg.channels.tau_days,
        cfg.labels.pca_delay_weeks,
    )
    return world, env
