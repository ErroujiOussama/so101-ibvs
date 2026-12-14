"""Read the trial rosbags into NumPy arrays."""

from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def messages(bag, topics=None):
    """Yield (topic, message, record time [s]) in recording order."""
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topics is None or topic in topics:
            yield topic, deserialize_message(raw, types[topic]), t * 1e-9


def servo_log(bag, active_only=True):
    """Servo time series; time starts at the first active control step."""
    st = [m for _, m, _ in messages(bag, {"/ibvs/state"})]
    t0 = next(stamp(m) for m in st if m.active)
    if active_only:
        st = [m for m in st if m.active]
    return dict(
        t0=t0, t=np.array([stamp(m) - t0 for m in st]),
        rms=np.array([m.rms_error_px if m.valid else np.nan for m in st]),
        q=np.array([m.joint_position for m in st]), qdot=np.array([m.joint_velocity for m in st]),
        twist=np.array([m.camera_twist for m in st]), target=np.array([m.target_twist for m in st]),
        gain=np.array([m.gain for m in st]), cond=np.array([m.condition for m in st]),
        converged=np.array([m.converged for m in st]),
        ids=[np.array(m.ref_id) for m in st], weight=[np.array(m.weight) for m in st],
        depth=[np.array(m.depth) for m in st])


def match_log(bag):
    """{image stamp: (ref ids, live pixels, reference pixels)}, plus latencies [ms]."""
    out, lat = {}, []
    for _, m, _ in messages(bag, {"/ibvs/matches"}):
        out[stamp(m)] = (np.array(m.ref_id), np.column_stack([m.u, m.v]), np.column_stack([m.u_ref, m.v_ref]))
        lat.append(m.latency_ms)
    return out, np.array(lat)


def latest(root, suite, condition):
    """Trial bags of the most recent run of a suite."""
    runs = sorted(p for p in (Path(root) / suite).iterdir() if (p / condition).is_dir())
    return sorted((runs[-1] / condition).iterdir())
