"""Legal routing rules and admissible channels, eqs. (1) and (9).

    red by rule                      -> {R}
    green by rule, presumed fugitive -> {V, B, J, R}   (importer status prevails)
    green by rule, otherwise         -> {V, B}         (post-clearance audit stays possible)
    discretionary                    -> {V, B, J, R}
"""

from __future__ import annotations

import numpy as np

from crtsim.interfaces import REGIME_DISCRETIONARY, REGIME_GREEN, REGIME_RED

_ALL = np.array([True, True, True, True])
_RED_ONLY = np.array([False, False, False, True])
_GREEN = np.array([True, True, False, False])


def legal_mask(regime: int, presumed_fugitive: bool) -> np.ndarray:
    if regime == REGIME_RED:
        return _RED_ONLY.copy()
    if regime == REGIME_GREEN and not presumed_fugitive:
        return _GREEN.copy()
    return _ALL.copy()


def legal_masks(regimes: np.ndarray, presumed_fugitive: np.ndarray) -> np.ndarray:
    """Vectorised version, shape (n, 4)."""
    n = regimes.shape[0]
    out = np.ones((n, 4), dtype=bool)
    red = regimes == REGIME_RED
    out[red] = _RED_ONLY
    green = (regimes == REGIME_GREEN) & ~presumed_fugitive
    out[green] = _GREEN
    return out


__all__ = ["legal_mask", "legal_masks", "REGIME_DISCRETIONARY", "REGIME_GREEN", "REGIME_RED"]
