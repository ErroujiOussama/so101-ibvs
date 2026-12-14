"""Point-feature geometry: normalisation and the interaction matrix."""

from __future__ import annotations

import numpy as np


def normalize(uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixels (N,2) -> normalised image coordinates."""
    return (np.asarray(uv, float) - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]


def interaction_matrix(xy: np.ndarray, inv_depth: np.ndarray) -> np.ndarray:
    """Stacked 2Nx6 interaction matrix, s_dot = L * (v, w).

    Chaumette & Hutchinson, "Visual servo control, Part I", 2006, Eq. (11).
    ``inv_depth`` is 1/Z, which keeps far points well conditioned.
    """
    x, y = xy[:, 0], xy[:, 1]
    iz = np.broadcast_to(np.asarray(inv_depth, float), x.shape)
    L = np.zeros((2 * len(x), 6))
    L[0::2, 0] = -iz
    L[0::2, 2] = x * iz
    L[0::2, 3] = x * y
    L[0::2, 4] = -(1.0 + x * x)
    L[0::2, 5] = y
    L[1::2, 1] = -iz
    L[1::2, 2] = y * iz
    L[1::2, 3] = 1.0 + y * y
    L[1::2, 4] = -x * y
    L[1::2, 5] = -x
    return L
