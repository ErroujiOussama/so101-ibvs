"""RViz view of the servo: match overlay, camera path, feature cloud, twist arrow."""

from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from so101_ibvs_interfaces.msg import FeatureMatches, ServoState
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from so101_ibvs.core.kinematics import SerialChain

INLIER = (115, 158, 0)  # BGR
OUTLIER = (0, 94, 213)
REFERENCE = (178, 114, 0)


def draw_overlay(bgr, uv, uv_ref, weights):
    """Live frame with each feature (dot), its goal (ring) and the error between."""
    img = bgr.copy()
    for p, r, w in zip(uv, uv_ref, weights):
        color = INLIER if w > 0.05 else OUTLIER
        p, r = tuple(int(round(v)) for v in p), tuple(int(round(v)) for v in r)
        cv2.line(img, p, r, color, 1, cv2.LINE_AA)
        cv2.circle(img, r, 4, REFERENCE, 1, cv2.LINE_AA)
        cv2.circle(img, p, 2, color, -1, cv2.LINE_AA)
    return img


class VizNode(Node):
    def __init__(self):
        super().__init__("ibvs_viz")
        self.declare_parameter("base_frame", "world")
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.bridge = CvBridge()
        self.images, self.matches = deque(maxlen=30), deque(maxlen=30)
        self.chain = self.K = None
        self.was_active = False
        self.path = Path()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "robot_description", self._on_urdf, latched)
        self.create_subscription(CameraInfo, "camera/camera_info", self._on_info, 5)
        self.create_subscription(Image, "camera/image_raw", self._on_image, qos_profile_sensor_data)
        self.create_subscription(FeatureMatches, "ibvs/matches", self._on_matches, 10)
        self.create_subscription(ServoState, "ibvs/state", self._on_state, 10)
        self.overlay_pub = self.create_publisher(Image, "ibvs/overlay", 5)
        self.path_pub = self.create_publisher(Path, "ibvs/camera_path", 5)
        self.marker_pub = self.create_publisher(MarkerArray, "ibvs/markers", 5)

    def _on_urdf(self, msg):
        self.chain = SerialChain.from_urdf(msg.data, self.get_parameter("base_frame").value,
                                           self.get_parameter("camera_frame").value)

    def _on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def _on_image(self, msg):
        self.images.append(msg)

    def _on_matches(self, msg):
        self.matches.append(msg)

    @staticmethod
    def _find(queue, stamp):
        return next((m for m in reversed(queue) if m.header.stamp == stamp), None)

    def _on_state(self, st):
        m, im = self._find(self.matches, st.header.stamp), self._find(self.images, st.header.stamp)
        if self.chain is None or self.K is None or m is None:
            return
        uv = np.column_stack([m.u, m.v])
        weights = np.array(st.weight) if len(st.weight) == len(uv) else np.ones(len(uv))
        if im is not None:
            img = draw_overlay(self.bridge.imgmsg_to_cv2(im, "bgr8"), uv,
                               np.column_stack([m.u_ref, m.v_ref]), weights)
            out = self.bridge.cv2_to_imgmsg(img, "bgr8")
            out.header = st.header
            self.overlay_pub.publish(out)

        base = self.get_parameter("base_frame").value
        T = self.chain.fk(np.array(st.joint_position))
        if st.active and not self.was_active:
            self.path = Path()
        self.was_active = st.active
        if st.active:
            ps = PoseStamped()
            ps.header.stamp, ps.header.frame_id = st.header.stamp, base
            ps.pose.position = _pt(T[:3, 3])
            ps.pose.orientation.w = 1.0
            self.path.header = ps.header
            self.path.poses.append(ps)
            self.path_pub.publish(self.path)
        self.marker_pub.publish(self._markers(st, T, uv, weights, base))

    def _markers(self, st, T, uv, weights, base):
        arr = MarkerArray()
        cloud = Marker(ns="features", type=Marker.SPHERE_LIST)
        cloud.header.frame_id, cloud.header.stamp = base, st.header.stamp
        cloud.scale.x = cloud.scale.y = cloud.scale.z = 0.004
        cloud.pose.orientation.w = 1.0
        if len(st.depth) == len(uv):
            rays = np.column_stack([(uv - self.K[[0, 1], [2, 2]]) / self.K[[0, 1], [0, 1]],
                                    np.ones(len(uv))])
            P = rays * np.array(st.depth)[:, None] @ T[:3, :3].T + T[:3, 3]
            for p, w in zip(P, weights):
                if w > 0.05:
                    cloud.points.append(_pt(p))
                    cloud.colors.append(ColorRGBA(r=0.0, g=0.62, b=0.45, a=1.0))
        arr.markers.append(cloud)
        arrow = Marker(ns="camera_velocity", type=Marker.ARROW)
        arrow.header = cloud.header
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.005, 0.012, 0.015
        arrow.color = ColorRGBA(r=0.84, g=0.37, b=0.0, a=1.0)
        arrow.pose.orientation.w = 1.0
        v = T[:3, :3] @ np.array(st.camera_twist[:3])
        arrow.points = [_pt(T[:3, 3]), _pt(T[:3, 3] + v)]
        if not st.active or np.linalg.norm(v) < 2e-3:
            arrow.action = Marker.DELETE
        arr.markers.append(arrow)
        return arr


def _pt(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def main():
    rclpy.init()
    node = VizNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
