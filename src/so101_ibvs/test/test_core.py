from pathlib import Path

import numpy as np
import pytest

from so101_ibvs.core.controller import IBVSController, ServoConfig
from so101_ibvs.core.depth import KinematicDepth
from so101_ibvs.core.features import interaction_matrix
from so101_ibvs.core.kinematics import SerialChain, inv_se3, rot_axis, rotation_angle
from so101_ibvs.core.robust import twist_irls

URDF = (Path(__file__).parent / "so101_test.urdf").read_text()
FOCAL = 528.0
Q_REF = np.array([0.1, -0.5, 0.6, 0.8, 0.1])


@pytest.fixture
def chain():
    return SerialChain.from_urdf(URDF, "base", "camera")


def exp_se3(xi, dt):
    """First-order-exact enough pose increment for a small body twist."""
    T = np.eye(4)
    th = np.linalg.norm(xi[3:])
    if th > 0:
        T[:3, :3] = rot_axis(xi[3:] / th, th * dt)
    T[:3, 3] = xi[:3] * dt
    return T


def project(T_bc, P):
    Pc = (P - T_bc[:3, 3]) @ T_bc[:3, :3]
    return Pc[:, :2] / Pc[:, 2:], Pc[:, 2]


def scene(T_bc, n=120, seed=0):
    """Random 3-D points inside the view of camera T_bc."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([-0.5, -0.38], [0.5, 0.38], (n, 2))
    Z = rng.uniform(0.2, 0.32, n)
    return np.column_stack([xy * Z[:, None], Z]) @ T_bc[:3, :3].T + T_bc[:3, 3]


def test_optical_axis_points_along_the_gripper(chain):
    assert chain.n == 5
    z_cam = chain.fk(np.zeros(5))[:3, 2]
    np.testing.assert_allclose(z_cam, [0, -1, 0], atol=1e-4)
    y_cam = chain.fk(np.zeros(5))[:3, 1]  # image "down" is world down
    np.testing.assert_allclose(y_cam, [0, 0, -1], atol=1e-4)


def test_jacobian_matches_finite_differences(chain):
    rng = np.random.default_rng(1)
    for _ in range(10):
        q = rng.uniform(-1.2, 1.2, 5)
        J, T0, h = chain.jacobian(q), chain.fk(q), 1e-6
        for k in range(5):
            dq = np.zeros(5)
            dq[k] = h
            dT = inv_se3(T0) @ chain.fk(q + dq)
            num = np.r_[dT[:3, 3], dT[2, 1], dT[0, 2], dT[1, 0]] / h
            np.testing.assert_allclose(J[:, k], num, atol=1e-5)


def test_interaction_matrix_matches_finite_differences(chain):
    T = chain.fk(Q_REF)
    P = scene(T)
    s, Z = project(T, P)
    xi, h = np.array([0.1, -0.2, 0.15, 0.3, -0.1, 0.4]), 1e-6
    s2, _ = project(T @ exp_se3(xi, h), P)
    np.testing.assert_allclose(interaction_matrix(s, 1 / Z) @ xi, ((s2 - s) / h).ravel(), atol=1e-4)


def test_irls_rejects_outliers(chain):
    T = chain.fk(Q_REF)
    P = scene(T)
    s, Z = project(T, P)
    L = interaction_matrix(s, 1 / Z)
    xi = np.array([0.02, -0.01, 0.015, 0.03, -0.02, 0.05])
    rng = np.random.default_rng(2)
    e = L @ xi + rng.normal(0, 0.5 / FOCAL, 2 * len(s))
    bad = rng.choice(len(s), 36, replace=False)  # 30 % gross outliers
    e.reshape(-1, 2)[bad] += rng.uniform(-0.3, 0.3, (36, 2))
    xi_hat, w = twist_irls(L, e, floor=0.5 / FOCAL)
    np.testing.assert_allclose(xi_hat, xi, atol=6e-3)
    gross = bad[np.linalg.norm((e - L @ xi).reshape(-1, 2)[bad], axis=1) > 0.05]
    assert (w[gross] < 0.01).all()


@pytest.mark.parametrize("rotation_sigma, tolerance", [(0.0, 0.05), (0.25, 0.20)])
def test_scene_depth_converges_with_motion(chain, rotation_sigma, tolerance):
    """Accurate when calibration is trusted; by default cautious but far better than the prior."""
    P = scene(chain.fk(Q_REF))
    ids = np.arange(len(P))
    depth = KinematicDepth(len(P), prior_depth=0.6, pixel_sigma=1 / FOCAL, rotation_sigma=rotation_sigma)
    rng = np.random.default_rng(3)
    for i in range(25):
        T = chain.fk(Q_REF + i * np.array([0.01, 0.006, 0, 0, 0]))
        s, Z = project(T, P)
        s = s + rng.normal(0, 0.3 / FOCAL, s.shape)
        rho = depth.estimate(ids, s, T)
        depth.commit(ids, s, T)
        if i == 0:
            np.testing.assert_allclose(1 / rho, 0.6)  # nothing observed yet
    assert abs(np.median(1 / rho) - np.median(Z)) < tolerance * np.median(Z)


def simulate(chain, cfg, dq0, handeye_deg=0.0, focal_scale=1.0, drift_px=0.0, outliers=0.0, noise=0.3, steps=220, dt=1 / 15, seed=0):
    rng = np.random.default_rng(seed)
    P = scene(chain.fk(Q_REF), seed=seed)
    s_ref, _ = project(chain.fk(Q_REF), P)
    T_err = np.eye(4)
    T_err[:3, :3] = rot_axis(np.ones(3) / np.sqrt(3), np.deg2rad(handeye_deg))
    ctl = IBVSController(chain.with_tip_offset(T_err), FOCAL * focal_scale, cfg, len(P))
    drift = rng.normal(0, drift_px / FOCAL, (len(P), 2, 5))  # viewpoint-dependent localisation
    q = Q_REF + dq0
    for k in range(steps):
        s, _ = project(chain.fk(q), P)
        s = s + drift @ (q - Q_REF) + rng.normal(0, noise / FOCAL, s.shape)
        bad = rng.random(len(P)) < outliers
        s[bad] = rng.uniform(-0.5, 0.5, (bad.sum(), 2))
        out = ctl.update(np.arange(len(P)), s / focal_scale, s_ref / focal_scale, np.ones(len(P)), q, k * dt)
        assert out.valid
        q = q + out.qdot * dt
    dT = inv_se3(chain.fk(Q_REF)) @ chain.fk(q)
    return np.linalg.norm(dT[:3, 3]), rotation_angle(dT[:3, :3])


OFFSETS = [[0.3, 0.1, -0.1, 0.1, 0.2], [-0.35, -0.15, 0.1, -0.15, -0.3], [0.2, 0.2, -0.3, 0.2, 0.4]]


@pytest.mark.parametrize("dq0", OFFSETS)
def test_closed_loop_converges(chain, dq0):
    t, r = simulate(chain, ServoConfig(), np.array(dq0))
    assert t < 1e-3 and r < np.deg2rad(0.3)


@pytest.mark.parametrize("handeye_deg, focal_scale", [(15.0, 1.0), (0.0, 0.8), (0.0, 1.25)])
@pytest.mark.parametrize("dq0", OFFSETS)
def test_calibration_errors_do_not_create_false_equilibria(chain, dq0, handeye_deg, focal_scale):
    t, r = simulate(chain, ServoConfig(), np.array(dq0), handeye_deg, focal_scale, drift_px=3.0)
    assert t < 1e-3 and r < np.deg2rad(0.3)


def test_points_cannot_drift_far_from_the_scene_depth(chain):
    """Independent point depths once absorbed the remaining error and stalled the servo."""
    P = scene(chain.fk(Q_REF))
    ids, depth = np.arange(len(P)), KinematicDepth(len(P), prior_depth=0.3, pixel_sigma=1 / FOCAL)
    rng = np.random.default_rng(5)
    for i in range(15):
        T = chain.fk(Q_REF + i * np.array([0.006, 0.004, 0, 0, 0]))
        s = project(T, P)[0] + rng.normal(0, 20 / FOCAL, (len(P), 2))  # useless tracks
        rho = depth.estimate(ids, s, T)
        depth.commit(ids, s, T)
    assert rho.max() / rho.min() <= 1.5 ** 2 + 1e-9


def test_closed_loop_survives_outliers_only_when_robust(chain):
    dq0 = np.array(OFFSETS[0])
    t, _ = simulate(chain, ServoConfig(), dq0, outliers=0.3)
    t_plain, _ = simulate(chain, ServoConfig(robust=False), dq0, outliers=0.3)
    assert t < 2e-3
    assert t_plain > 5 * t


def test_joint_limits_and_velocity_bound_are_respected(chain):
    cfg = ServoConfig()
    ctl = IBVSController(chain, FOCAL, cfg, 120)
    q = Q_REF.copy()
    q[0] = chain.upper[0]
    P = scene(chain.fk(q))
    s, _ = project(chain.fk(q), P)
    goal = q + np.array([0.5, 0, 0, 0, 0])  # beyond the stop
    s_ref, _ = project(chain.fk(goal), P)
    out = ctl.update(np.arange(120), s, s_ref, np.ones(120), q, 0.0)
    assert out.qdot[0] <= 0.0
    assert np.abs(out.qdot).max() <= cfg.max_joint_vel + 1e-9


def test_feedforward_reduces_tracking_lag(chain):
    P0 = scene(chain.fk(Q_REF))
    s_ref, _ = project(chain.fk(Q_REF), P0)
    final = {}
    for ff in (False, True):
        ctl = IBVSController(chain, FOCAL, ServoConfig(target_feedforward=ff, estimate_depth=False,
                                                       prior_depth=0.26), 120)
        q, dt = Q_REF.copy(), 1 / 15
        for k in range(90):  # target orbits the base at 0.1 rad/s
            R = rot_axis(np.array([0, 0, 1.0]), 0.1 * k * dt)
            base = np.array([0.0207909, -0.0230745, 0])
            s, _ = project(chain.fk(q), (P0 - base) @ R.T + base)
            out = ctl.update(np.arange(120), s, s_ref, np.ones(120), q, k * dt)
            q = q + out.qdot * dt
        final[ff] = out.rms_px
    assert final[True] < 0.3 * final[False]
