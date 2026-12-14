"""Robust weighting of feature correspondences.

Follows the M-estimation idea of Comport, Marchand & Chaumette, "Statistically
robust 2D visual servoing", T-RO 2006. The scale is taken on the residual of a
camera-twist fit, not on the raw feature error: in a 3-D scene the raw error
legitimately varies from point to point, whereas the residual of a 6-DoF fit is
large only for correspondences no rigid motion can explain.
"""

from __future__ import annotations

import numpy as np

TUKEY_C = 4.6851


def mad_scale(r: np.ndarray, floor: float) -> float:
    """Robust standard deviation of non-negative 2-D residual norms."""
    # The median of a Rayleigh variable is 1.1774 sigma.
    return max(float(np.median(r)) / 1.1774, floor)


def tukey(r: np.ndarray, sigma: float) -> np.ndarray:
    u = r / (TUKEY_C * sigma)
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def twist_irls(L: np.ndarray, e: np.ndarray, floor: float, w0: np.ndarray | None = None,
               iterations: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``L xi ~ e`` robustly. Returns (xi, per-point weights in [0, 1])."""
    n = len(e) // 2
    prior = np.ones(n) if w0 is None else np.asarray(w0, float)
    w = prior.copy()
    xi = np.zeros(6)
    for _ in range(iterations):
        sw = np.repeat(np.sqrt(w), 2)
        xi = np.linalg.lstsq(L * sw[:, None], e * sw, rcond=1e-6)[0]
        r = np.linalg.norm((e - L @ xi).reshape(-1, 2), axis=1)
        w_new = prior * tukey(r, mad_scale(r, floor))
        if np.count_nonzero(w_new) < 4:
            break
        converged = np.abs(w_new - w).max() < 1e-3
        w = w_new
        if converged:
            break
    return xi, w
