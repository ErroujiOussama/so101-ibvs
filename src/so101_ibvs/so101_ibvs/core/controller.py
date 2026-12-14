"""Joint-space image-based visual servoing for an eye-in-hand arm."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .depth import KinematicDepth
from .features import interaction_matrix
from .kinematics import SerialChain
from .robust import twist_irls


@dataclass
class ServoConfig:
    gain_zero: float = 1.6  # gain at zero error [1/s]
    gain_inf: float = 0.6  # gain at large error [1/s]
    gain_slope: float = 12.0  # slope of the gain at zero error
    damping: float = 0.002  # damped least squares, relative to sigma_max
    max_joint_vel: float = 0.8  # [rad/s]
    limit_margin: float = 0.03  # [rad] kept from the joint stops
    min_matches: int = 8
    interaction: str = "mean"  # "mean" | "current" | "desired"
    robust: bool = True
    estimate_depth: bool = True
    prior_depth: float = 0.30  # [m]
    depth_rotation_sigma: float = 0.25  # see KinematicDepth.rotation_sigma
    target_feedforward: bool = False  # compensate a moving target
    feedforward_alpha: float = 0.5  # low-pass on the target twist


@dataclass
class ServoOutput:
    valid: bool
    qdot: np.ndarray
    reason: str = ""
    error: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    inv_depth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rms_px: float = np.nan
    gain: float = 0.0
    twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    target_twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    condition: float = np.nan


def adaptive_gain(cfg: ServoConfig, err: float) -> float:
    """ViSP-style gain: gentle far from the goal, fast close to it."""
    span = cfg.gain_zero - cfg.gain_inf
    if span <= 1e-9:
        return cfg.gain_zero
    return span * float(np.exp(-cfg.gain_slope * err / span)) + cfg.gain_inf


class IBVSController:
    """q_dot = -lambda (W L J)^+ W (s - s*), solved with joint constraints."""

    def __init__(self, chain: SerialChain, focal_px: float, cfg: ServoConfig, n_ref: int):
        self.chain, self.focal, self.cfg = chain, focal_px, cfg
        self.depth = KinematicDepth(n_ref, cfg.prior_depth, pixel_sigma=1.0 / focal_px,
                                    rotation_sigma=cfg.depth_rotation_sigma)
        self._prev = None
        self._target_twist = np.zeros(6)

    def reset(self):
        self.depth.reset()
        self._prev = None
        self._target_twist = np.zeros(6)

    def update(self, ids, s, s_ref, scores, q, stamp: float) -> ServoOutput:
        """One control step.

        ids: reference keypoint index per match; s, s_ref: current and reference
        normalised coordinates (N,2); scores: matcher confidence in [0,1];
        q: joint positions when the image was taken; stamp: image time [s].
        """
        cfg, n = self.cfg, self.chain.n
        if len(ids) < cfg.min_matches:
            self._prev = None
            return ServoOutput(False, np.zeros(n), "too few matches")

        J_cam = self.chain.jacobian(q)
        if cfg.estimate_depth:
            T_bc = self.chain.fk(q)
            rho = self.depth.estimate(ids, s, T_bc)
        else:
            rho = np.full(len(ids), 1.0 / cfg.prior_depth)

        if cfg.interaction == "mean":
            # Second-order accurate approximation (Malis 2004).
            L = 0.5 * (interaction_matrix(s, rho) + interaction_matrix(s_ref, rho))
        elif cfg.interaction == "current":
            L = interaction_matrix(s, rho)
        elif cfg.interaction == "desired":
            L = interaction_matrix(s_ref, rho)
        else:
            raise ValueError(f"unknown interaction matrix '{cfg.interaction}'")

        e = (s - s_ref).ravel()
        if cfg.robust:
            # Far from the goal the linear model itself is only good to a few percent
            # of the displacement; without this, correct matches would be rejected.
            size = float(np.median(np.linalg.norm(e.reshape(-1, 2), axis=1)))
            _, w = twist_irls(L, e, floor=max(0.5 / self.focal, 0.05 * size), w0=scores)
            if np.count_nonzero(w > 0.05) < cfg.min_matches:
                self._prev = None
                return ServoOutput(False, np.zeros(n), "too few inliers")
        else:
            w = np.ones(len(ids))
        if cfg.estimate_depth:
            self.depth.commit(ids, s, T_bc, w > 0.5 * np.median(w[w > 0]))

        err2 = (e.reshape(-1, 2) ** 2).sum(axis=1)
        rms = float(np.sqrt((w * err2).sum() / w.sum()))
        gain = adaptive_gain(cfg, rms)

        xi_t = self._estimate_target_twist(ids, s, L, w, J_cam, q, stamp)
        sw = np.repeat(np.sqrt(w / w.sum()), 2)
        A = (L * sw[:, None]) @ J_cam
        b = -(gain * e + L @ xi_t) * sw
        qdot, cond = self._solve(A, b, q)
        return ServoOutput(True, qdot, "", e.reshape(-1, 2), w, rho, rms * self.focal, gain,
                           J_cam @ qdot, xi_t, cond)

    def _estimate_target_twist(self, ids, s, L, w, J_cam, q, stamp):
        """Apparent feature drift that the arm's own motion does not explain."""
        if not self.cfg.target_feedforward:
            return np.zeros(6)
        prev, self._prev = self._prev, (ids.copy(), s.copy(), np.array(q, float), stamp)
        if prev is None:
            return self._target_twist
        ids0, s0, q0, t0 = prev
        dt = stamp - t0
        _, a, b = np.intersect1d(ids, ids0, return_indices=True)
        if dt <= 1e-3 or len(a) < self.cfg.min_matches:
            return self._target_twist
        flow = (s[a] - s0[b]).ravel() / dt
        rows = np.column_stack([2 * a, 2 * a + 1]).ravel()
        own = L[rows] @ (J_cam @ ((np.asarray(q) - q0) / dt))
        sw = np.repeat(np.sqrt(w[a]), 2)
        if np.count_nonzero(w[a]) < self.cfg.min_matches:
            return self._target_twist
        xi = np.linalg.lstsq(L[rows] * sw[:, None], (flow - own) * sw, rcond=1e-3)[0]
        self._target_twist += self.cfg.feedforward_alpha * (xi - self._target_twist)
        return self._target_twist

    def _solve(self, A, b, q):
        """Damped least squares; joints pushing into a stop are removed and re-solved."""
        cfg, n = self.cfg, self.chain.n
        lo = self.chain.lower + cfg.limit_margin
        hi = self.chain.upper - cfg.limit_margin
        free = np.ones(n, bool)
        qdot, cond = np.zeros(n), np.nan
        for _ in range(n):
            U, S, Vt = np.linalg.svd(A[:, free], full_matrices=False)
            if np.isnan(cond):
                cond = float(S[0] / max(S[-1], 1e-12))
            mu = cfg.damping * S[0]
            qdot = np.zeros(n)
            qdot[free] = Vt.T @ (S / (S * S + mu * mu) * (U.T @ b))
            blocked = free & (((q <= lo) & (qdot < 0)) | ((q >= hi) & (qdot > 0)))
            if not blocked.any():
                break
            free &= ~blocked
            if not free.any():
                qdot = np.zeros(n)
                break
        peak = np.abs(qdot).max()
        if peak > cfg.max_joint_vel:  # scale, so the direction is preserved
            qdot *= cfg.max_joint_vel / peak
        return qdot, cond
