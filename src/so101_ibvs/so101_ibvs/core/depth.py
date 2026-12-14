"""Feature depth from the robot's own motion.

IBVS needs the depth Z of every point in its interaction matrix. Each live
feature is identified by the reference keypoint it is matched to, so it forms a
track over time, and joint encoders give the camera pose at each frame. Depth is
then a linear multi-view triangulation with known poses: the information used by
the observer of De Luca, Oriolo & Robuffo Giordano (IJRR 2008), in batch form.
No scene model and no depth sensor are involved.

Estimation is hierarchical. One scene depth is estimated first; single points may
deviate from it only a little. Fully independent depths are a trap: near a pose
with a small residual error they can absorb that error as fictitious structure,
and the servo stalls in a false equilibrium.

Assumes a static target: if the target moves, its motion is absorbed into depth.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .kinematics import inv_se3, rotation_angle


class KinematicDepth:
    def __init__(self, n_ref: int, prior_depth: float, window: int = 12,
                 min_baseline: float = 0.004, pixel_sigma: float = 1.0 / 550.0,
                 rotation_sigma: float = 0.25, prior_rel_sigma: float = 0.5,
                 point_rel_sigma: float = 0.15, z_range: tuple[float, float] = (0.05, 2.0)):
        """
        n_ref: number of reference keypoints (track ids are 0..n_ref-1)
        prior_depth: depth assumed before any motion [m]
        min_baseline: camera travel needed before a new view is stored [m]
        pixel_sigma: feature noise in normalised coordinates
        rotation_sigma: feature error per radian of rotation between two views.
            With an imperfect hand-eye or focal calibration, rotation leaks into
            apparent parallax; 0.25 covers about 15 deg or 25 % of such error.
        prior_rel_sigma: relative 1-sigma uncertainty of the prior inverse depth
        point_rel_sigma: relative 1-sigma spread of points about the scene depth
        """
        self.n_ref = n_ref
        self.prior = prior_depth
        self.min_baseline = min_baseline
        self.pixel_sigma = pixel_sigma
        self.rotation_sigma = rotation_sigma
        self.prior_rel_sigma = prior_rel_sigma
        self.point_rel_sigma = point_rel_sigma
        self.z_range = z_range
        self._views: deque = deque(maxlen=window)

    def reset(self):
        self._views.clear()

    def estimate(self, ids: np.ndarray, xy: np.ndarray, T_bc: np.ndarray) -> np.ndarray:
        """Return the inverse depth [1/m] of the current points.

        ids: reference keypoint index of each point; xy: normalised coordinates;
        T_bc: camera pose in the robot base frame when the image was taken.
        """
        n = len(ids)
        num, den = np.zeros(n), np.zeros(n)
        view_rho, view_info = [], []
        ray = np.column_stack([xy, np.ones(n)])
        for T_old, table, valid in self._views:
            T = inv_se3(T_old) @ T_bc  # current camera -> old camera
            a, t = ray @ T[:3, :3].T, T[:3, 3]
            # In the old camera the point is ~ a + rho * t with rho = 1/Z. Its image m
            # must satisfy m * (a_z + rho t_z) = a_xy + rho t_xy, linear in rho.
            m, ok = table[ids], valid[ids]
            g = t[:2] - m * t[2]
            h = m * a[:, 2:] - a[:, :2]
            gg, gh = (g * g).sum(axis=1), (g * h).sum(axis=1)
            if ok.sum() < 8 or np.median(gg[ok]) < 1e-10:
                continue
            var = self.pixel_sigma ** 2 + (self.rotation_sigma * rotation_angle(T[:3, :3])) ** 2
            num += np.where(ok, gh / var, 0.0)
            den += np.where(ok, gg / var, 0.0)
            view_rho.append(np.median(gh[ok] / np.maximum(gg[ok], 1e-12)))
            view_info.append(np.median(gg[ok]) / var)

        rho = self._scene_inverse_depth(np.array(view_rho), np.array(view_info))
        info = 1.0 / (self.point_rel_sigma * rho) ** 2
        return np.clip((num + info * rho) / (den + info), rho / 1.5, rho * 1.5)

    def _scene_inverse_depth(self, rho: np.ndarray, info: np.ndarray) -> float:
        """Fuse the per-view medians with the prior.

        Calibration errors are shared by all points and all views, so neither adds
        independent evidence: the total information is that of the best view.
        """
        prior = 1.0 / self.prior
        if not len(rho):
            return prior
        rho = np.clip(rho, 1.0 / self.z_range[1], 1.0 / self.z_range[0])
        best, info0 = info.max(), 1.0 / (self.prior_rel_sigma * prior) ** 2
        return float((best * (rho @ info) / info.sum() + info0 * prior) / (best + info0))

    def commit(self, ids, xy, T_bc, inlier=None):
        """Add a view to the history, keeping only the points flagged as inliers."""
        if self._views:
            moved = np.linalg.norm(T_bc[:3, 3] - self._views[-1][0][:3, 3])
            if moved < self.min_baseline:
                return
        table = np.zeros((self.n_ref, 2))
        valid = np.zeros(self.n_ref, bool)
        keep = np.ones(len(ids), bool) if inlier is None else np.asarray(inlier, bool)
        table[ids[keep]] = xy[keep]
        valid[ids[keep]] = True
        self._views.append((T_bc.copy(), table, valid))
