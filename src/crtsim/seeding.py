"""Independent random streams derived from one master seed (principle P4).

Each component draws only from its own stream. Two agents run with the same
seed therefore face exactly the same declarations and the same fraud
(common random numbers), whatever they do.

The order of STREAMS is part of the reproducibility contract: new streams may
be appended at the end, never inserted or reordered.
"""

from __future__ import annotations

import numpy as np

STREAMS = (
    "design",    # latent types, flow and fraud at week 0, attribute laws
    "regimes",   # rupture permutations
    "arrivals",  # weekly volumes and latent types of declarations
    "features",  # observable attributes x_i
    "outcomes",  # U_i and G_i, eq. (S1)
    "agent",     # the agent's own randomness
    "operators", # v1: importer and broker populations (appended, never reordered)
)


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children)}
