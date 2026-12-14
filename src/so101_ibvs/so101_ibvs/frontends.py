"""Feature front-ends with one interface: detect once, match against a reference.

    frontend = create("aliked_lightglue")
    reference = frontend.detect(bgr)
    i_ref, i_live, score = frontend.match(reference, frontend.detect(bgr2))
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    xy: np.ndarray  # (N, 2) pixel coordinates
    data: object  # whatever the matcher needs


class _LightGlue:
    """Learned detector + LightGlue (Lindenberger et al., ICCV 2023)."""

    def __init__(self, detector: str, max_keypoints: int):
        import torch
        from lightglue import ALIKED, LightGlue, SuperPoint
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls = {"aliked": ALIKED, "superpoint": SuperPoint}[detector]
        self.extractor = cls(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features=detector).eval().to(self.device)

    def detect(self, bgr):
        rgb = self.torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
        with self.torch.inference_mode():
            f = self.extractor.extract(rgb.to(self.device), resize=None)
        return Features(f["keypoints"][0].cpu().numpy(), f)

    def match(self, ref, live):
        if not len(ref.xy) or not len(live.xy):
            return _none()
        with self.torch.inference_mode():
            out = self.matcher({"image0": ref.data, "image1": live.data})
        m = out["matches"][0].cpu().numpy()
        return m[:, 0], m[:, 1], out["scores"][0].cpu().numpy()


class _SuperGlue:
    """SuperPoint + SuperGlue, the front-end of the first version of this project.

    Magic Leap's licence does not allow redistribution, so neither code nor
    weights are included. Point SUPERGLUE_PATH at a clone of
    github.com/magicleap/SuperGluePretrainedNetwork to enable it.
    """

    def __init__(self, max_keypoints: int):
        path = os.environ.get("SUPERGLUE_PATH")
        if not path:
            raise RuntimeError("set SUPERGLUE_PATH to a SuperGluePretrainedNetwork checkout")
        sys.path.insert(0, path)
        import torch
        from models.superglue import SuperGlue
        from models.superpoint import SuperPoint
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sp = SuperPoint({"nms_radius": 4, "keypoint_threshold": 0.005,
                              "max_keypoints": max_keypoints}).eval().to(self.device)
        self.sg = SuperGlue({"weights": "indoor", "sinkhorn_iterations": 20,
                             "match_threshold": 0.2}).eval().to(self.device)

    def detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img = self.torch.from_numpy(gray / 255.0).float()[None, None].to(self.device)
        with self.torch.inference_mode():
            p = self.sp({"image": img})
        d = {"keypoints": p["keypoints"][0][None], "descriptors": p["descriptors"][0][None],
             "scores": p["scores"][0][None], "image": img}
        return Features(p["keypoints"][0].cpu().numpy(), d)

    def match(self, ref, live):
        if not len(ref.xy) or not len(live.xy):
            return _none()
        data = {f"{k}{i}": v for i, f in enumerate((ref, live)) for k, v in f.data.items()}
        with self.torch.inference_mode():
            out = self.sg(data)
        m = out["matches0"][0].cpu().numpy()
        i = np.flatnonzero(m >= 0)
        return i, m[i], out["matching_scores0"][0].cpu().numpy()[i]


class _Classical:
    """SIFT or ORB with a ratio test and mutual check."""

    def __init__(self, kind: str, max_keypoints: int):
        if kind == "sift":
            self.det, self.norm, self.ratio = cv2.SIFT_create(max_keypoints), cv2.NORM_L2, 0.8
        else:
            self.det, self.norm, self.ratio = cv2.ORB_create(max_keypoints), cv2.NORM_HAMMING, 0.8

    def detect(self, bgr):
        kps, desc = self.det.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)
        xy = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
        return Features(xy, desc)

    def match(self, ref, live):
        if len(ref.xy) < 2 or len(live.xy) < 2:
            return _none()
        bf = cv2.BFMatcher(self.norm)
        back = {m.queryIdx: m.trainIdx for m in bf.match(live.data, ref.data)}
        keep = [(a.queryIdx, a.trainIdx, 1.0 - a.distance / max(b.distance, 1e-6))
                for a, b in bf.knnMatch(ref.data, live.data, k=2)
                if a.distance < self.ratio * b.distance and back.get(a.trainIdx) == a.queryIdx]
        if not keep:
            return _none()
        i, j, s = map(np.array, zip(*keep))
        return i, j, np.clip(0.5 + s, 0, 1)


def _none():
    return np.zeros(0, int), np.zeros(0, int), np.zeros(0)


FRONTENDS = {
    "aliked_lightglue": lambda n: _LightGlue("aliked", n),
    "superpoint_lightglue": lambda n: _LightGlue("superpoint", n),
    "superpoint_superglue": _SuperGlue,
    "sift": lambda n: _Classical("sift", n),
    "orb": lambda n: _Classical("orb", n),
}


def create(name: str, max_keypoints: int = 512):
    if name not in FRONTENDS:
        raise ValueError(f"unknown front-end '{name}', choose from {sorted(FRONTENDS)}")
    return FRONTENDS[name](max_keypoints)


def verify_epipolar(p_ref: np.ndarray, p_live: np.ndarray, threshold_px: float = 2.0) -> np.ndarray:
    """Inlier mask of a fundamental-matrix MAGSAC++ fit (valid for non-planar scenes)."""
    if len(p_ref) < 12:
        return np.ones(len(p_ref), bool)
    try:
        _, mask = cv2.findFundamentalMat(p_ref.astype(np.float64), p_live.astype(np.float64),
                                         cv2.USAC_MAGSAC, threshold_px, 0.999, 2000)
    except cv2.error:
        mask = None
    if mask is None or mask.sum() < 8:
        return np.ones(len(p_ref), bool)
    return mask.ravel().astype(bool)
