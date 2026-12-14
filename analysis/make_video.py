#!/usr/bin/env python3
"""Compose a video from a trial bag recorded with images.

    python3 analysis/make_video.py <bag> out.mp4 [--compare <other bag>] [--title "..."]

Left: third-person camera. Right: wrist camera with matches, and the error curve.
Plays at simulated real time. Needs ffmpeg.
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bagio import messages, servo_log, stamp

FPS, W, H = 30, 1280, 720
INK, MUTED, BLUE, ORANGE = (26, 26, 26), (110, 110, 110), "#2a78d6", "#eb6834"


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


class Clip:
    def __init__(self, bag):
        self.log = servo_log(bag)
        self.images = {"/observer/image_raw/compressed": [], "/ibvs/overlay/compressed": []}
        for topic, m, _ in messages(bag, set(self.images)):
            self.images[topic].append((stamp(m) - self.log["t0"], bytes(m.data)))

    def frame(self, topic, t):
        seq = self.images[topic]
        k = np.searchsorted([s[0] for s in seq], t, side="right") - 1
        return decode(seq[max(k, 0)][1])

    def error(self, t):
        k = np.searchsorted(self.log["t"], t, side="right") - 1
        return self.log["rms"][max(k, 0)]


def curve_background(clips, names, tmax, w, h, log_scale):
    """Static axes plus a function mapping (t, error) to panel pixels."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    for c, n, col in zip(clips, names, (BLUE, ORANGE)):
        ax.plot([], [], color=col, lw=2, label=n)
    ax.set_xlim(0, tmax)
    top = max(np.nanmax(c.log["rms"]) for c in clips)
    ax.set_yscale("log" if log_scale else "linear")
    ax.set_ylim(*((0.05, top * 1.6) if log_scale else (0, top * 1.1)))
    ax.set_xlabel("time [s]")
    ax.set_ylabel("feature error [px]")
    ax.grid(color="#e3e3e3", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    if len(clips) > 1:
        ax.legend(frameon=False, loc="lower left")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.2)
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR).copy()
    to_px = ax.transData.transform
    plt.close(fig)
    return img, lambda t, e: np.column_stack([to_px(np.column_stack([t, e]))[:, 0], h - to_px(np.column_stack([t, e]))[:, 1]])


def text(img, s, org, scale=0.6, color=INK, bold=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)


def hex_bgr(c):
    return tuple(int(c[i:i + 2], 16) for i in (5, 3, 1))


def fit(img, w, h, anchor=0.5):
    """Crop to the aspect ratio of (w, h), then resize. anchor: 0 keeps the left edge, 1 the right."""
    ih, iw = img.shape[:2]
    cw = min(iw, int(ih * w / h))
    ch = min(ih, int(iw * h / w))
    x, y = int((iw - cw) * anchor), (ih - ch) // 2
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--names", nargs=2, default=["robust (this work)", "plain least squares"])
    ap.add_argument("--title", default="SO-101 image-based visual servoing")
    ap.add_argument("--linear", action="store_true", help="linear error axis")
    ap.add_argument("--anchor", type=float, default=0.8, help="horizontal crop of the third-person view")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold the first and last frame")
    a = ap.parse_args()

    clips = [Clip(a.bag)] + ([Clip(a.compare)] if a.compare else [])
    tmax = min(c.log["t"][-1] for c in clips)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    top = 48
    if a.compare:
        pw, ph, cw, ch = 640, 360, 640, H - top - 360
    else:
        pw, ph, cw, ch = 416, 312, 416, H - top - 312
    bg, px = curve_background(clips, a.names, tmax, cw, ch, not a.linear)
    n_hold = int(a.hold * FPS)
    ts = np.r_[np.zeros(n_hold), np.arange(0, tmax, 1 / FPS), np.full(n_hold, tmax)]
    for t in ts:
        img = np.full((H, W, 3), 255, np.uint8)
        text(img, a.title, (18, 32), 0.7, bold=2)
        text(img, f"t = {t:4.1f} s   Gazebo, real-time speed", (W - 400, 32), 0.55, MUTED)
        plot = bg.copy()
        for c, col in zip(clips, (BLUE, ORANGE)):
            k = (c.log["t"] <= t) & np.isfinite(c.log["rms"])
            if k.sum() > 1:
                cv2.polylines(plot, [np.round(px(c.log["t"][k], c.log["rms"][k]) * 8).astype(np.int32)], False,
                              hex_bgr(col), 2, cv2.LINE_AA, shift=3)
        if a.compare:
            for i, (c, n, col) in enumerate(zip(clips, a.names, (BLUE, ORANGE))):
                x = i * 640
                img[top:top + ph, x:x + pw] = fit(c.frame("/observer/image_raw/compressed", t), pw, ph)
                cv2.rectangle(img, (x, top), (x + 270, top + 30), (255, 255, 255), -1)
                cv2.rectangle(img, (x, top), (x + 6, top + 30), hex_bgr(col), -1)
                text(img, n, (x + 16, top + 21), 0.55)
            img[top + ph:, :640] = plot
            for i, c in enumerate(clips):
                x = 640 + i * 320
                img[top + ph:top + ph + 240, x:x + 320] = fit(c.frame("/ibvs/overlay/compressed", t), 320, 240)
                text(img, f"{a.names[i]}", (x + 8, top + ph + 264), 0.45)
                text(img, f"{c.error(t):.1f} px", (x + 8, top + ph + 288), 0.6, bold=2)
        else:
            img[top:, :W - pw] = fit(clips[0].frame("/observer/image_raw/compressed", t), W - pw, H - top, a.anchor)
            img[top:top + ph, W - pw:] = fit(clips[0].frame("/ibvs/overlay/compressed", t), pw, ph)
            img[top + ph:, W - pw:] = plot
            cv2.rectangle(img, (0, H - 44), (250, H), (255, 255, 255), -1)
            text(img, f"error {clips[0].error(t):6.1f} px", (16, H - 15), 0.7, bold=2)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
