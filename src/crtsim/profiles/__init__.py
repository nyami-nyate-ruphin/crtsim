"""Profile models g_v, eq. (3)."""

from __future__ import annotations

from crtsim.config import ProfileConfig
from crtsim.profiles.fixed import FixedProfiles


def make_profile_model(cfg: ProfileConfig, n_types: int):
    if cfg.model == "fixed":
        return FixedProfiles(n_types, cfg.refit_period)
    if cfg.model == "clustering":
        raise NotImplementedError("Learned profiles (clustering) are planned for v4.")
    raise ValueError(f"Unknown profile model: {cfg.model}")


__all__ = ["FixedProfiles", "make_profile_model"]
