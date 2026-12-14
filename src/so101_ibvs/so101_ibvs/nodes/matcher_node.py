"""Match every camera frame against a reference image."""

import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from so101_ibvs_interfaces.msg import FeatureMatches
from std_srvs.srv import Trigger

from so101_ibvs.frontends import create, verify_epipolar


class MatcherNode(Node):
    def __init__(self):
        super().__init__("ibvs_matcher")
        self.declare_parameter("frontend", "aliked_lightglue")
        self.declare_parameter("max_keypoints", 512)
        self.declare_parameter("epipolar_threshold_px", 2.0)
        self.declare_parameter("reference_image", "")
        # Fraction of the image, from the bottom, where the gripper is visible.
        self.declare_parameter("mask_bottom", 0.0)
        # Fault injection for robustness studies; keep 0 in normal use.
        self.declare_parameter("inject_outlier_ratio", 0.0)

        self.bridge = CvBridge()
        self.frontends = {}
        self.name = None
        self.reference = None
        self.ref_bgr = None
        self.last = None
        self.rng = np.random.default_rng(0)
        self._load(self.get_parameter("frontend").value)

        self.pub = self.create_publisher(FeatureMatches, "ibvs/matches", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.ref_pub = self.create_publisher(Image, "ibvs/reference_image", latched)
        # Depth 1: always work on the newest frame, never on a backlog.
        qos = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability)
        self.create_subscription(Image, "camera/image_raw", self._on_image, qos)
        self.create_service(Trigger, "ibvs/set_reference", self._on_set_reference)

        path = self.get_parameter("reference_image").value
        if path:
            img = cv2.imread(path)
            if img is None:
                raise RuntimeError(f"cannot read reference image '{path}'")
            self._set_reference(img)

    def _load(self, name):
        if name not in self.frontends:
            self.get_logger().info(f"loading front-end '{name}'")
            fe = create(name, self.get_parameter("max_keypoints").value)
            noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
            for _ in range(3):  # warm-up, so that the first frames are not slow
                fe.match(fe.detect(noise), fe.detect(noise))
            self.frontends[name] = fe
        self.name = name

    def _detect(self, bgr):
        frac = self.get_parameter("mask_bottom").value
        if frac > 0:
            bgr = bgr.copy()
            bgr[int(bgr.shape[0] * (1 - frac)):] = 0
        return self.frontends[self.name].detect(bgr)

    def _set_reference(self, bgr):
        self.ref_bgr = bgr.copy()
        self.reference = self._detect(bgr)
        self.ref_pub.publish(self.bridge.cv2_to_imgmsg(bgr, "bgr8"))
        self.get_logger().info(f"reference set: {len(self.reference.xy)} keypoints ({self.name})")

    def _on_set_reference(self, _, res):
        if self.last is None:
            res.success, res.message = False, "no image received yet"
        else:
            self._set_reference(self.last)
            res.success, res.message = True, f"{len(self.reference.xy)} keypoints"
        return res

    def _on_image(self, msg):
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.last = bgr
        wanted = self.get_parameter("frontend").value
        if wanted != self.name:
            self._load(wanted)
            if self.ref_bgr is not None:
                self._set_reference(self.ref_bgr)
            return  # this frame is stale after loading a network
        if self.reference is None:
            return
        t0 = time.perf_counter()
        live = self._detect(bgr)
        i, j, score = self.frontends[self.name].match(self.reference, live)
        p_ref, p_live = self.reference.xy[i], live.xy[j].copy()
        n_raw = len(i)
        ok = verify_epipolar(p_ref, p_live, self.get_parameter("epipolar_threshold_px").value)
        i, score, p_ref, p_live = i[ok], score[ok], p_ref[ok], p_live[ok]
        latency = (time.perf_counter() - t0) * 1e3

        # Injected after RANSAC on purpose: this stresses the controller itself.
        ratio = self.get_parameter("inject_outlier_ratio").value
        if ratio > 0 and len(i):
            bad = self.rng.random(len(i)) < ratio
            h, w = bgr.shape[:2]
            p_live[bad] = self.rng.uniform([0, 0], [w, h], (int(bad.sum()), 2))

        out = FeatureMatches(header=msg.header, frontend=self.name, latency_ms=latency,
                             n_reference=len(self.reference.xy), n_raw=n_raw)
        out.ref_id = i.astype(np.int32).tolist()
        out.u, out.v = p_live[:, 0].astype(float).tolist(), p_live[:, 1].astype(float).tolist()
        out.u_ref, out.v_ref = p_ref[:, 0].astype(float).tolist(), p_ref[:, 1].astype(float).tolist()
        out.score = score.astype(float).tolist()
        if rclpy.ok():
            self.pub.publish(out)


def main():
    # The networks run on the GPU. Large CPU thread pools only fight with the
    # simulator and the other nodes, which shows up directly as servo latency.
    cv2.setNumThreads(2)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:  # fine for the classical front-ends
        pass
    rclpy.init()
    node = MatcherNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
