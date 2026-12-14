"""Closed-loop servo: feature matches in, joint position commands out."""

from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo, JointState
from so101_ibvs_interfaces.msg import FeatureMatches, ServoState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool

from so101_ibvs.core.controller import IBVSController, ServoConfig
from so101_ibvs.core.features import normalize
from so101_ibvs.core.kinematics import SerialChain, rot_axis

TUNABLE = ("gain_zero", "gain_inf", "gain_slope", "damping", "max_joint_vel", "min_matches",
           "interaction", "robust", "estimate_depth", "prior_depth", "depth_rotation_sigma", "target_feedforward",
           "feedforward_alpha")


def to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class ServoNode(Node):
    def __init__(self):
        super().__init__("ibvs_servo")
        self.declare_parameter("base_frame", "world")
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("command_rate", 50.0)
        self.declare_parameter("feature_timeout", 0.4)
        self.declare_parameter("converged_px", 1.0)
        self.declare_parameter("converged_frames", 10)
        # Deliberate calibration errors for robustness studies; keep at 0 and 1.
        self.declare_parameter("inject_handeye_deg", 0.0)
        self.declare_parameter("inject_focal_scale", 1.0)
        defaults = ServoConfig()
        for name in TUNABLE:
            self.declare_parameter(name, getattr(defaults, name))

        self.chain = self.K = self.ctl = None
        self.active = False
        self.joints = deque(maxlen=300)  # (t, q), about 3 s
        self.qdot = np.zeros(0)
        self.q_cmd = None
        self.t_feature = -np.inf
        self.n_ok = 0

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "robot_description", self._on_urdf, latched)
        self.create_subscription(CameraInfo, "camera/camera_info", self._on_info, 10)
        self.create_subscription(JointState, "joint_states", self._on_joints, 50)
        self.create_subscription(FeatureMatches, "ibvs/matches", self._on_matches, 1)
        self.cmd_pub = self.create_publisher(Float64MultiArray, "arm_position_controller/commands", 10)
        self.state_pub = self.create_publisher(ServoState, "ibvs/state", 10)
        self.create_service(SetBool, "ibvs/enable", self._on_enable)
        self.dt = 1.0 / self.get_parameter("command_rate").value
        self.create_timer(self.dt, self._on_timer)

    # -- inputs ------------------------------------------------------------
    def _on_urdf(self, msg):
        self.chain = SerialChain.from_urdf(msg.data, self.get_parameter("base_frame").value,
                                           self.get_parameter("camera_frame").value)
        self.qdot = np.zeros(self.chain.n)
        self.get_logger().info(f"kinematic chain ready: joints {self.chain.joint_names}")

    def _on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def _on_joints(self, msg):
        if self.chain is None:
            return
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in self.chain.joint_names):
            q = np.array([msg.position[idx[n]] for n in self.chain.joint_names])
            self.joints.append((to_sec(msg.header.stamp), q))

    def _joints_at(self, t):
        """Joint positions interpolated at the image time stamp."""
        ts = np.array([x[0] for x in self.joints])
        k = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        a = np.clip((t - ts[k - 1]) / max(ts[k] - ts[k - 1], 1e-6), 0.0, 1.0)
        return (1 - a) * self.joints[k - 1][1] + a * self.joints[k][1]

    def _on_enable(self, req, res):
        if req.data and (self.chain is None or self.K is None or len(self.joints) < 2):
            res.success, res.message = False, "waiting for robot_description, camera_info, joint_states"
            return res
        self.active = req.data
        self.ctl = None  # rebuilt from the current parameters
        self.qdot = np.zeros_like(self.qdot)
        self.q_cmd = self.joints[-1][1].copy() if req.data else None
        self.n_ok = 0
        res.success, res.message = True, "servoing" if req.data else "stopped"
        return res

    # -- control -----------------------------------------------------------
    def _build(self, n_ref):
        cfg = ServoConfig(**{k: self.get_parameter(k).value for k in TUNABLE})
        T = np.eye(4)
        T[:3, :3] = rot_axis(np.ones(3) / np.sqrt(3), np.radians(self.get_parameter("inject_handeye_deg").value))
        self.K_used = self.K.copy()
        self.K_used[[0, 1], [0, 1]] *= self.get_parameter("inject_focal_scale").value
        self.ctl = IBVSController(self.chain.with_tip_offset(T), self.K_used[0, 0], cfg, n_ref)
        self.method = cfg.interaction + ("+robust" if cfg.robust else "+lsq")

    def _on_matches(self, msg):
        if self.chain is None or self.K is None or len(self.joints) < 2:
            return
        if self.ctl is None or self.ctl.depth.n_ref != msg.n_reference:
            self._build(msg.n_reference)
        stamp = to_sec(msg.header.stamp)
        q = self._joints_at(stamp)
        ids = np.array(msg.ref_id, int)
        s = normalize(np.column_stack([msg.u, msg.v]), self.K_used)
        s_ref = normalize(np.column_stack([msg.u_ref, msg.v_ref]), self.K_used)
        out = self.ctl.update(ids, s, s_ref, np.array(msg.score), q, stamp)
        qdot, rms = out.qdot, out.rms_px

        if self.active:
            self.qdot = qdot if out.valid else np.zeros(self.chain.n)
            if out.valid:
                self.t_feature = self._now()
        below = out.valid and rms < self.get_parameter("converged_px").value
        self.n_ok = self.n_ok + 1 if below else 0

        st = ServoState(header=msg.header, method=self.method, active=self.active, valid=out.valid,
                        reason=out.reason, rms_error_px=float(rms), gain=float(out.gain),
                        condition=float(out.condition))
        st.converged = self.n_ok >= self.get_parameter("converged_frames").value
        st.camera_twist = out.twist.tolist()
        st.target_twist = out.target_twist.tolist()
        st.joint_position = q.tolist()
        st.joint_velocity = np.asarray(qdot).tolist()
        st.ref_id = ids.astype(np.int32).tolist()
        st.weight = out.weights.tolist()
        st.depth = (1.0 / out.inv_depth).tolist() if len(out.inv_depth) else []
        self.state_pub.publish(st)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_timer(self):
        if not self.active or self.q_cmd is None:
            return
        if self._now() - self.t_feature > self.get_parameter("feature_timeout").value:
            self.qdot = np.zeros(self.chain.n)  # features lost: hold position
        self.q_cmd = np.clip(self.q_cmd + self.qdot * self.dt, self.chain.lower, self.chain.upper)
        self.cmd_pub.publish(Float64MultiArray(data=self.q_cmd.tolist()))


def main():
    rclpy.init()
    node = ServoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
