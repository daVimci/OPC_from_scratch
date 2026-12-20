"""Scoring functions shared by both OPC algorithms.

These live apart from the algorithms so that neither has to import the
other, and so that a mask from any source can be scored the same way.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mask_perimeter", "pattern_error"]


def pattern_error(printed: np.ndarray, target: np.ndarray) -> int:
    """Number of pixels where the printed pattern disagrees with the target."""
    return int(np.count_nonzero(np.asarray(printed) != np.asarray(target)))


def mask_perimeter(mask: np.ndarray) -> int:
    """Number of 4-connected boundary transitions.

    A mask that is ragged at the pixel level has a far longer perimeter than a
    clean Manhattan one of the same area, so this separates masks that print
    alike but differ completely in manufacturability.
    """
    mask = np.asarray(mask) > 0.5
    horizontal = np.count_nonzero(mask[:, 1:] != mask[:, :-1])
    vertical = np.count_nonzero(mask[1:, :] != mask[:-1, :])
    return int(horizontal + vertical)
