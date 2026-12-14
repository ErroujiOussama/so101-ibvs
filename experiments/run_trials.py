#!/usr/bin/env python3
"""Run servo trials in Gazebo and score them against ground truth.

    ros2 launch so101_bringup simulation.launch.py gui:=false
    ros2 launch so101_ibvs ibvs.launch.py rviz:=false
    python3 experiments/run_trials.py experiments/suites/main.yaml --out results

Every trial does what a user would do: teach a view at q_ref, move the objects,
put the arm somewhere else, start the servo. The servo node never sees the object
displacement or the goal pose; this script uses them only for scoring.

One rosbag2 (mcap) per trial is written to <out>/bags/<suite>/<condition>/<index>.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.serialization import serialize_message
from ros_gz_interfaces.srv import SetEntityPose
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from so101_ibvs.core.kinematics import SerialChain, inv_se3, rot_axis, rotation_angle
from so101_ibvs_interfaces.msg import FeatureMatches, ServoState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

Q_REF = np.array([0.0, -0.5, 0.6, 0.8, 0.0])
SCENE = np.array([0.36, 0.0])  # nominal object-group position on the table
IMAGE_TOPICS = ("camera/image_raw", "observer/image_raw", "ibvs/overlay")
Z_AXIS = np.array([0.0, 0.0, 1.0])
# Values every condition starts from, so that no setting leaks between conditions.
DEFAULTS = {
    "ibvs_servo": dict(gain_zero=1.6, gain_inf=0.6, interaction="mean", robust=True,
                       estimate_depth=True, prior_depth=0.30, target_feedforward=False,
                       inject_handeye_deg=0.0, inject_focal_scale=1.0),
    "ibvs_matcher": dict(frontend="aliked_lightglue", inject_outlier_ratio=0.0),
}


def displacement(alpha, radial, lateral=0.0):
    """Planar motion of the objects: radial/lateral shift, then rotation about the pan axis.

    (alpha, radial) spans exactly the planar motions a 5-DoF SO-101 can follow
    while reproducing the taught view; `lateral` leaves that set.
    """
    D = np.eye(4)
    D[:3, :3] = rot_axis(Z_AXIS, alpha)
    D[:3, 3] = D[:3, :3] @ np.array([radial, lateral, 0.0])
    return D


def ik(chain, T_goal, q0, iters=200):
    """Damped Gauss-Newton on the camera pose. Returns (q, |t| error, rotation error)."""
    q = np.array(q0, float)
    for _ in range(iters):
        dT = inv_se3(chain.fk(q)) @ T_goal
        R = dT[:3, :3]
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        J = chain.jacobian(q)
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), np.r_[dT[:3, 3], w])
        q = np.clip(q, chain.lower, chain.upper)
    dT = inv_se3(chain.fk(q)) @ T_goal
    return q, np.linalg.norm(dT[:3, 3]), rotation_angle(dT[:3, :3])


class Runner(Node):
    def __init__(self, images=False):
        super().__init__("trial_runner", parameter_overrides=[
            Parameter("use_sim_time", value=True)])
        self.chain, self.q, self.states = None, None, []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "robot_description", self._on_urdf, latched)
        self.create_subscription(JointState, "joint_states", self._on_joints, 50)
        self.create_subscription(ServoState, "ibvs/state", self._on_state, 50)
        self.create_subscription(FeatureMatches, "ibvs/matches", lambda m: self._rec("ibvs/matches", m), 50)
        self.create_subscription(CameraInfo, "camera/camera_info", lambda m: self._rec("camera/camera_info", m), 5)
        self.bridge = CvBridge()
        if images:
            for t in IMAGE_TOPICS:
                self.create_subscription(Image, t, lambda m, t=t: self._rec_jpeg(t, m),
                                         qos_profile_sensor_data)
        self.writer, self.topics = None, {}
        self.cmd = self.create_publisher(Float64MultiArray, "arm_position_controller/commands", 10)
        self.srv_pose = self.create_client(SetEntityPose, "/world/tabletop/set_pose")
        self.srv_ref = self.create_client(Trigger, "ibvs/set_reference")
        self.srv_enable = self.create_client(SetBool, "ibvs/enable")
        self.srv_params = {n: self.create_client(SetParameters, f"{n}/set_parameters") for n in DEFAULTS}
        for c in [self.srv_pose, self.srv_ref, self.srv_enable, *self.srv_params.values()]:
            if not c.wait_for_service(60.0):
                raise RuntimeError(f"service {c.srv_name} is not available")
        if not self.wait(lambda: self.chain is not None and self.q is not None, 60):
            raise RuntimeError("no robot_description or joint_states: are the controllers running?")

    # -- ROS plumbing --------------------------------------------------------
    def _on_urdf(self, msg):
        self.chain = SerialChain.from_urdf(msg.data, "world", "camera_optical_frame")

    def _on_joints(self, msg):
        if self.chain:
            idx = {n: i for i, n in enumerate(msg.name)}
            self.q = np.array([msg.position[idx[n]] for n in self.chain.joint_names])
        self._rec("joint_states", msg)

    def _on_state(self, msg):
        self.states.append(msg)
        self._rec("ibvs/state", msg)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, cond, timeout):
        """Spin until cond() or `timeout` seconds of simulated time."""
        t0, wall = None, time.time()
        while not cond():
            rclpy.spin_once(self, timeout_sec=0.05)
            t = self.now()
            t0 = t if t0 is None and t > 0 else t0
            if t0 is not None and t - t0 > timeout:
                return False
            if time.time() - wall > 20 * timeout + 30:
                raise RuntimeError("simulation clock stalled")
        return True

    def sleep(self, seconds):
        self.wait(lambda: False, seconds)

    def call(self, client, request):
        fut = client.call_async(request)
        if not self.wait(fut.done, 60):
            raise RuntimeError(f"{client.srv_name} timed out")
        return fut.result()

    def set_params(self, node, values):
        res = self.call(self.srv_params[node], SetParameters.Request(
            parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in values.items()]))
        bad = [r.reason for r in res.results if not r.successful]
        if bad:
            raise RuntimeError(f"{node}: {bad}")

    # -- recording -----------------------------------------------------------
    def start_bag(self, path, images):
        self.topics = {"ibvs/state": "so101_ibvs_interfaces/msg/ServoState",
                       "ibvs/matches": "so101_ibvs_interfaces/msg/FeatureMatches",
                       "joint_states": "sensor_msgs/msg/JointState",
                       "camera/camera_info": "sensor_msgs/msg/CameraInfo"}
        if images:
            self.topics |= {f"{t}/compressed": "sensor_msgs/msg/CompressedImage" for t in IMAGE_TOPICS}
        path.parent.mkdir(parents=True, exist_ok=True)
        w = SequentialWriter()
        w.open(StorageOptions(uri=str(path), storage_id="mcap"), ConverterOptions("cdr", "cdr"))
        for i, (t, typ) in enumerate(self.topics.items()):
            w.create_topic(TopicMetadata(id=i, name="/" + t, type=typ, serialization_format="cdr"))
        self.writer = w

    def stop_bag(self):
        self.writer = None  # closing happens on destruction

    def _rec(self, topic, msg):
        if self.writer is not None and topic in self.topics:
            self.writer.write("/" + topic, serialize_message(msg), self.get_clock().now().nanoseconds)

    def _rec_jpeg(self, topic, msg):
        if self.writer is not None:
            out = CompressedImage(header=msg.header, format="jpeg")
            ok, buf = cv2.imencode(".jpg", self.bridge.imgmsg_to_cv2(msg, "bgr8"),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.data = buf.tobytes()
            self._rec(f"{topic}/compressed", out)

    # -- actions -------------------------------------------------------------
    def move_arm(self, q_goal, seconds=1.5):
        q0, t0 = self.q.copy(), self.now()
        while (a := (self.now() - t0) / seconds) < 1.0:
            s = a * a * (3 - 2 * a)
            self.cmd.publish(Float64MultiArray(data=(q0 + s * (q_goal - q0)).tolist()))
            rclpy.spin_once(self, timeout_sec=0.01)
        self.cmd.publish(Float64MultiArray(data=np.asarray(q_goal, float).tolist()))
        if not self.wait(lambda: np.abs(self.q - q_goal).max() < 2e-3, 6):
            self.get_logger().warn(f"arm did not settle, error {np.abs(self.q - q_goal).max():.4f} rad")
        self.sleep(0.3)

    def _pose_request(self, D):
        p = D @ np.array([*SCENE, 0.0, 1.0])
        yaw = np.arctan2(D[1, 0], D[0, 0])
        req = SetEntityPose.Request()
        req.entity.name, req.entity.type = "target_scene", 2  # MODEL
        req.pose = Pose()
        req.pose.position.x, req.pose.position.y = float(p[0]), float(p[1])
        req.pose.orientation.z, req.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        return req

    def place_scene(self, D):
        if not self.call(self.srv_pose, self._pose_request(D)).success:
            raise RuntimeError("Gazebo refused to move the objects")

    def enable(self, on):
        res = self.call(self.srv_enable, SetBool.Request(data=on))
        if not res.success:
            raise RuntimeError(res.message)

    def teach(self):
        self.enable(False)
        self.place_scene(np.eye(4))
        self.move_arm(Q_REF)
        self.sleep(0.7)  # let the displaced frames drain
        res = self.call(self.srv_ref, Trigger.Request())
        if not res.success:
            raise RuntimeError(res.message)
        self.q_taught = self.q.copy()
        self.get_logger().info(f"taught view: {res.message}")

    # -- trials --------------------------------------------------------------
    def sample(self, rng, spec):
        """Draw (displacement, start configuration) with the objects still in view."""
        amp = np.array(spec.get("start_offset", [0.25, 0.15, 0.15, 0.15, 0.35]))
        for _ in range(2000):
            D = displacement(rng.uniform(-1, 1) * spec.get("alpha", 0.35),
                             rng.uniform(-1, 1) * spec.get("radial", 0.03),
                             rng.uniform(-1, 1) * spec.get("lateral", 0.0))
            q_goal, et, er = ik(self.chain, D @ self.chain.fk(Q_REF), Q_REF)
            if not spec.get("lateral") and (et > 1e-4 or er > 1e-3):
                continue
            q0 = q_goal + rng.uniform(-1, 1, 5) * amp
            T = self.chain.fk(q0)
            c = T[:3, :3].T @ ((D @ np.array([*SCENE, 0.02, 1]))[:3] - T[:3, 3])
            inside = c[2] > 0.15 and abs(c[0] / c[2]) < 0.35 and abs(c[1] / c[2]) < 0.28
            if inside and T[2, 3] > 0.16 and (q0 > self.chain.lower + .1).all() and (q0 < self.chain.upper - .1).all():
                return D, q0
        raise RuntimeError("no valid start found")

    def pose_error(self, D):
        dT = inv_se3(D @ self.chain.fk(self.q_taught)) @ self.chain.fk(self.q)
        return 1e3 * np.linalg.norm(dT[:3, 3]), np.degrees(rotation_angle(dT[:3, :3]))

    def run(self, D, q0, duration, bag, images=False, motion=None, replay=False):
        self.enable(False)
        self.place_scene(D)
        self.move_arm(q0)
        self.sleep(0.5)
        e0 = self.pose_error(D)
        self.start_bag(bag, images)
        self.sleep(0.4 if not images else 1.0)
        self.states.clear()
        t0 = self.now()
        if replay:  # no vision: go back to the taught joint angles
            self.move_arm(self.q_taught)
            self.sleep(1.0)
        else:
            self.enable(True)
        if replay:
            pass
        elif motion:
            while (t := self.now() - t0) < duration:
                if t > motion.get("delay", 4.0):
                    tau = t - motion.get("delay", 4.0)
                    a = motion["amplitude"] * np.sin(2 * np.pi * tau / motion["period"])
                    self.srv_pose.call_async(self._pose_request(displacement(a, 0.0) @ D))
                self.wait(lambda: False, 0.02)
        else:
            self.sleep(duration)
        e1 = self.pose_error(D)
        self.enable(False)
        self.sleep(0.2)
        self.stop_bag()
        st = [s for s in self.states if s.active]
        stamp = lambda s: s.header.stamp.sec + s.header.stamp.nanosec * 1e-9
        valid = [s for s in st if s.valid]
        tail = [s.rms_error_px for s in valid if stamp(s) > t0 + duration - 1.0]
        first = next((stamp(s) - t0 for s in valid if s.converged), np.nan)
        return dict(start_mm=e0[0], start_deg=e0[1], final_mm=e1[0], final_deg=e1[1],
                    final_px=float(np.mean(tail)) if tail else np.nan, settle_s=first,
                    valid_ratio=len(valid) / max(len(st), 1), rate_hz=len(st) / duration,
                    matches=float(np.mean([len(s.ref_id) for s in st])) if st else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--bags", type=Path, default=None, help="where to put rosbags (default <out>/bags)")
    ap.add_argument("--only", nargs="*", help="rerun only these conditions, keep the rest of the CSV")
    args = ap.parse_args()
    suite = yaml.safe_load(args.suite.read_text())
    name = args.suite.stem
    run_id = time.strftime("%Y%m%d_%H%M%S")
    bags = (args.bags or args.out / "bags") / name / run_id
    args.out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Runner(suite.get("images", False))
    for n, v in (suite.get("defaults") or {}).items():
        DEFAULTS[n].update(v)
    node.set_params("ibvs_matcher", DEFAULTS["ibvs_matcher"])
    node.sleep(1.0)
    node.teach()

    # The same trials for every condition: a paired comparison.
    rng = np.random.default_rng(suite.get("seed", 0))
    trials = [node.sample(rng, suite.get("sampling", {})) for _ in range(suite["trials"])]
    rows = []
    for cond, over in suite["conditions"].items():
        if args.only and cond not in args.only:
            continue
        over = over or {}
        for n in DEFAULTS:
            node.set_params(n, DEFAULTS[n] | over.get(n, {}))
        node.sleep(2.0 if "ibvs_matcher" in over else 0.3)
        for i, (D, q0) in enumerate(trials):
            r = node.run(D, q0, suite.get("duration", 10.0), bags / cond / f"{i:03d}",
                         suite.get("images", False), over.get("motion"), over.get("replay", False))
            row = dict(suite=name, condition=cond, trial=i,
                       alpha_deg=round(float(np.degrees(np.arctan2(D[1, 0], D[0, 0]))), 3),
                       shift_mm=round(float(1e3 * np.linalg.norm(D[:3, 3])), 3),
                       **{k: round(float(v), 4) for k, v in r.items()})
            rows.append(row)
            print(f"{cond:24s} #{i:02d}  {r['start_mm']:6.1f} mm {r['start_deg']:5.1f} deg  ->  "
                  f"{r['final_mm']:7.2f} mm {r['final_deg']:6.2f} deg  {r['final_px']:7.2f} px  "
                  f"settle {r['settle_s']:5.2f} s  {r['rate_hz']:4.1f} Hz  {r['matches']:.0f} matches", flush=True)
    path = args.out / f"{name}.csv"
    if args.only and path.exists():  # keep the conditions that were not rerun
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["condition"] not in args.only] + rows
        order = list(suite["conditions"])
        rows.sort(key=lambda r: order.index(r["condition"]) if r["condition"] in order else len(order))
    with open(args.out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out / f'{name}.csv'}; bags in {bags}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
