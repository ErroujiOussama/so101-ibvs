#!/usr/bin/env python3
"""Build every figure from rosbags and result CSVs.

    python3 analysis/make_figures.py --results results --bags ~/so101_bags --out docs/figures

Writes a vector PDF for papers and a PNG for the README. Figures whose data is
missing are skipped with a message.
"""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bagio import latest, match_log, messages, servo_log, stamp
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from so101_ibvs.core.kinematics import SerialChain

COL, FULL = 3.5, 7.16  # IEEE column and text widths [in]
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e3e3e3"
BLUE, ORANGE, GREEN, YELLOW, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#8a8a8a"
SUCCESS_MM, SUCCESS_DEG = 2.0, 0.5

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.2, "legend.frameon": False, "legend.handlelength": 1.4,
    "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def tag(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", pad=4)


def load(results, suite):
    with open(results / f"{suite}.csv") as f:
        rows = list(csv.DictReader(f))
    return [{k: v if k in ("suite", "condition") else float(v) for k, v in r.items()} for r in rows]


def column(rows, cond, key):
    return np.array([r[key] for r in rows if r["condition"] == cond])


def success(rows, cond):
    return np.mean((column(rows, cond, "final_mm") < SUCCESS_MM) & (column(rows, cond, "final_deg") < SUCCESS_DEG))


def strip(ax, rows, conds, labels, colors, key="final_mm", note=True):
    """Every trial as a dot, the median as a bar, on a log axis."""
    rng = np.random.default_rng(0)
    for i, (c, col) in enumerate(zip(conds, colors)):
        y = column(rows, c, key)
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=9, color=col, alpha=0.75, lw=0.3, ec="white", zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color=INK, lw=1.3, zorder=4)
        if note:
            ax.text(i, 1.02, f"{100 * success(rows, c):.0f}%", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(range(len(conds)), labels)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.grid(axis="x", visible=False)


# -- bag helpers -----------------------------------------------------------
def frames(bag, topic, times, t0):
    """Frames of a compressed image topic closest to `times` (seconds after t0)."""
    best = {t: (np.inf, None) for t in times}
    for _, m, _ in messages(bag, {topic}):
        for t in times:
            d = abs(stamp(m) - t0 - t)
            if d < best[t][0]:
                best[t] = (d, bytes(m.data))
    return [cv2.cvtColor(cv2.imdecode(np.frombuffer(best[t][1], np.uint8), 1), cv2.COLOR_BGR2RGB) for t in times]


def bare(ax, img):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set(visible=True, color=MUTED, lw=0.5)


# -- figures ---------------------------------------------------------------
def fig_convergence(a):
    bag = latest(a.bags, "showcase", "ours")[0]
    log, (matches, _) = servo_log(bag), match_log(bag)
    t, t0 = log["t"], log["t0"]
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 3.7), gridspec_kw=dict(hspace=0.5, wspace=0.36))

    ax = axs[0, 0]
    bare(ax, frames(bag, "/camera/image_raw/compressed", [t[-1]], t0)[0])
    tracks = {}
    for s in sorted(k for k in matches if k >= t0):
        for i, p in zip(matches[s][0], matches[s][1]):
            tracks.setdefault(i, []).append(p)
    goal = {i: r for m in matches.values() for i, r in zip(m[0], m[2])}
    long = sorted((i for i in tracks if len(tracks[i]) > 0.9 * len(t)), key=lambda i: i)[::8]
    ax.add_collection(LineCollection([np.array(tracks[i]) for i in long], colors="white", lw=1.5, alpha=0.7))
    ax.add_collection(LineCollection([np.array(tracks[i]) for i in long], colors=BLUE, lw=0.8))
    ax.scatter(*np.array([tracks[i][0] for i in long]).T, s=7, color=ORANGE, ec="white", lw=0.3, zorder=3)
    ax.scatter(*np.array([goal[i] for i in long]).T, s=12, fc="none", ec="white", lw=0.8, zorder=4)
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    tag(ax, "a", "features, start (dot) to goal (ring)")

    ax = axs[0, 1]
    ax.semilogy(t, log["rms"], color=BLUE)
    ax.axhline(1.0, color=MUTED, lw=0.7, ls=(0, (4, 3)))
    ax.text(t[-1], 1.12, "1 px", ha="right", fontsize=7, color=MUTED)
    ax.set(xlabel="time [s]", ylabel="RMS feature error [px]")
    tag(ax, "b", "feature error")

    chain = SerialChain.from_urdf((Path(__file__).parent.parent / "src/so101_ibvs/test/so101_test.urdf").read_text(),
                                  "base", "camera")
    # Test URDF has the pan axis off-origin and the arm along -Y; map to the world frame.
    P = np.array([chain.fk(q)[:3, 3] for q in log["q"]])
    P = np.column_stack([-P[:, 1] - 0.0230745, P[:, 0] - 0.0207909, P[:, 2]]) * 1e3
    axs[0, 2].remove()
    ax3 = fig.add_subplot(2, 3, 3, projection="3d")
    ax3.plot(*P.T, color=BLUE, lw=1.4)
    ax3.plot(*np.array([P[0], P[-1]]).T, color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax3.scatter(*P[0], color=ORANGE, s=14, depthshade=False)
    ax3.scatter(*P[-1], color=INK, s=14, depthshade=False)
    ax3.set_xlabel("x [mm]", labelpad=-7)
    ax3.set_ylabel("y [mm]", labelpad=-6)
    ax3.set_zlabel("z [mm]", labelpad=-7)
    ax3.tick_params(pad=-3, labelsize=6)
    ax3.locator_params(nbins=4)
    ax3.view_init(24, -56)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.set_facecolor("white")
        axis._axinfo["grid"].update(color=GRID, linewidth=0.5)
    ax3.set_title("(c) camera path", loc="left", pad=4)

    for ax, d, scale, unit, names, letter, title in (
            (axs[1, 0], log["twist"][:, :3], 1e3, "mm/s", ["$v_x$", "$v_y$", "$v_z$"], "d", "camera linear velocity"),
            (axs[1, 1], log["twist"][:, 3:], 1, "rad/s", [r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"], "e",
             "camera angular velocity"),
            (axs[1, 2], log["qdot"], 1, "rad/s", [f"$\\dot q_{i}$" for i in range(1, 6)], "f", "joint velocity")):
        for k, (n, c) in enumerate(zip(names, (BLUE, ORANGE, GREEN, YELLOW, VIOLET))):
            ax.plot(t, d[:, k] * scale, color=c, label=n, lw=1.0)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set(xlabel="time [s]", ylabel=f"[{unit}]")
        ax.legend(ncol=2 if len(names) > 3 else 1, loc="best", labelspacing=0.2, columnspacing=0.8)
        tag(ax, letter, title)
    save(fig, a.out, "convergence")


def fig_filmstrip(a):
    bag = latest(a.bags, "showcase", "ours")[0]
    log = servo_log(bag)
    times = [0.0, 1.0, 2.0, 5.0]
    rows = (("/observer/image_raw/compressed", "third person"), ("/ibvs/overlay/compressed", "wrist camera"))
    fig, axs = plt.subplots(2, 4, figsize=(FULL, 2.72), gridspec_kw=dict(hspace=0.04, wspace=0.03))
    for r, (topic, label) in enumerate(rows):
        for c, (tt, img) in enumerate(zip(times, frames(bag, topic, times, log["t0"]))):
            if r == 0:
                img = img[:, 160:1120]  # same 4:3 shape as the wrist camera
                axs[r, c].set_title(f"t = {tt:.0f} s,  error {log['rms'][np.argmin(abs(log['t'] - tt))]:.1f} px", fontsize=8, pad=3)
            bare(axs[r, c], img)
        axs[r, 0].set_ylabel(label)
    save(fig, a.out, "filmstrip")


def fig_benchmark(a):
    rows = load(a.results, "main")
    conds = ["ours", "classical", "replay"]
    labels = ["ours", "classical\nIBVS", "joint\nreplay"]
    colors = [BLUE, GREEN, GREY]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.15), gridspec_kw=dict(wspace=0.36))
    strip(axs[0], rows, conds, labels, colors)
    axs[0].axhline(SUCCESS_MM, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    axs[0].set_ylabel("final position error [mm]")
    strip(axs[1], rows, conds, labels, colors, "final_deg", note=False)
    axs[1].axhline(SUCCESS_DEG, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    axs[1].set_ylabel("final rotation error [deg]")
    for ax, l, s in ((axs[0], "a", "position"), (axs[1], "b", "rotation")):
        ax.set_title(f"({l}) {s}", loc="left", pad=13)
    ax = axs[2]
    for c, lab, col in zip(conds[:2], ["ours", "classical IBVS"], colors):
        curves, grid = [], np.linspace(0, 11.5, 116)
        for bag in latest(a.bags, "main", c):
            log = servo_log(bag)
            ok = np.isfinite(log["rms"])
            curves.append(np.interp(grid, log["t"][ok], log["rms"][ok]))
        lo, mid, hi = np.percentile(curves, [25, 50, 75], axis=0)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.18, lw=0)
        ax.semilogy(grid, mid, color=col, label=lab)
    ax.legend()
    ax.set(xlabel="time [s]", ylabel="RMS feature error [px]")
    ax.set_title("(c) convergence, median and IQR", loc="left", pad=13)
    save(fig, a.out, "benchmark")


def fig_robustness(a):
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw=dict(wspace=0.34))
    specs = (
        ("outliers", ["r0.0", "r0.2", "r0.4"], ["0", "20", "40"], ("robust", "plain"),
         ("M-estimator", "least squares"), "wrong matches [%]"),
        ("depth", ["z0.08", "z0.25", "z0.8"], ["0.08", "0.25", "0.80"], ("estimated", "fixed"),
         ("depth from motion", "fixed depth"), "assumed depth [m]  (true: about 0.25)"))
    for ax, letter, (suite, levels, ticks, kinds, names, xlabel) in zip(axs, "ab", specs):
        rows = load(a.results, suite)
        key = "final_mm" if suite == "outliers" else "settle_s"
        rng = np.random.default_rng(0)
        for k, (kind, name, col) in enumerate(zip(kinds, names, (BLUE, ORANGE))):
            for i, lv in enumerate(levels):
                y = column(rows, f"{lv}_{kind}", key)
                x = i + (k - 0.5) * 0.36
                ax.scatter(x + rng.uniform(-0.09, 0.09, len(y)), y, s=8, color=col, alpha=0.75, lw=0.3, ec="white", zorder=3,
                           label=name if i == 0 else None)
                if np.isfinite(y).any():
                    ax.plot([x - 0.14, x + 0.14], [np.nanmedian(y)] * 2, color=INK, lw=1.3, zorder=4)
                if np.isnan(y).any():
                    ax.text(x, 0.99, f"{int(np.isnan(y).sum())}/{len(y)}\nnot settled", transform=ax.get_xaxis_transform(),
                            ha="center", va="top", fontsize=6, color=MUTED)
        if key == "final_mm":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 12)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.5, len(ticks) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("final position error [mm]" if key == "final_mm" else "time to 1 px [s]")
        ax.legend(loc="center left" if suite == "outliers" else "center right",
                  bbox_to_anchor=(0, 0.67) if suite == "outliers" else (1, 0.5), handletextpad=0.1, borderpad=0)
        tag(ax, letter, "outlier rejection" if suite == "outliers" else "depth prior")
    rows = load(a.results, "calibration")
    conds = ["exact", "handeye_5deg", "handeye_15deg", "focal_0.8", "focal_1.25"]
    strip(axs[2], rows, conds, ["exact", "mount\n5°", "mount\n15°", "focal\n×0.8", "focal\n×1.25"], [BLUE] * 5, note=False)
    axs[2].tick_params(axis="x", labelsize=6)
    axs[2].set_ylabel("final position error [mm]")
    tag(axs[2], "c", "calibration error")
    save(fig, a.out, "robustness")


def fig_tracking(a):
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, T, letter in zip(axs, (16, 8), "ab"):
        for kind, name, col in (("fb", "feedback only", ORANGE), ("ff", "with feed-forward", BLUE)):
            for i, bag in enumerate(latest(a.bags, "tracking", f"T{T}_{kind}")):
                log = servo_log(bag)
                ax.plot(log["t"], log["rms"], color=col, lw=1.0, alpha=0.9 if i == 0 else 0.35, label=name if i == 0 else None)
        ax.axvspan(0, 4, color="#f3f3f3", lw=0, zorder=0)
        ax.text(1.0, 0.98, "target still", transform=ax.get_xaxis_transform(), va="top", fontsize=7, color=MUTED)
        ax.set(xlabel="time [s]", xlim=(0, 20), ylim=(0, 145))
        # Peak target speed at 0.36 m from the base axis.
        tag(ax, letter, f"period {T} s, peak target speed {1e3 * 0.36 * 0.25 * 2 * np.pi / T:.0f} mm/s")
    axs[0].set_ylabel("RMS feature error [px]")
    axs[1].legend(loc="upper right", ncol=2, borderaxespad=0)
    save(fig, a.out, "tracking")


def fig_frontends(a):
    rows = load(a.results, "frontends")
    conds = ["aliked_lightglue", "superpoint_superglue", "sift", "orb"]
    labels = ["ALIKED\nLightGlue", "SuperPoint\nSuperGlue", "SIFT", "ORB"]
    colors = [BLUE, VIOLET, GREEN, ORANGE]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.0), gridspec_kw=dict(wspace=0.36))
    strip(axs[0], rows, conds, labels, colors)
    axs[0].axhline(SUCCESS_MM, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    axs[0].set_ylabel("final position error [mm]")
    axs[0].set_title("(a) accuracy", loc="left", pad=13)
    first, lat = [], []
    for c in conds:
        f, l = [], []
        for bag in latest(a.bags, "frontends", c):
            log, (_, ms) = servo_log(bag), match_log(bag)
            f.append(len(log["ids"][0]))
            l.append(np.median(ms))
        first.append(f)
        lat.append(l)
    rng = np.random.default_rng(0)
    for ax, data, ylabel, title in ((axs[1], first, "inlier matches", "(b) matches at the start pose"),
                                    (axs[2], lat, "latency [ms]", "(c) detection + matching")):
        for i, (d, col) in enumerate(zip(data, colors)):
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(d)), d, s=9, color=col, alpha=0.75, lw=0.3, ec="white", zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color=INK, lw=1.3, zorder=4)
        ax.set_xticks(range(4), labels)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=13)
    for ax in axs:
        ax.tick_params(axis="x", labelsize=6)
    save(fig, a.out, "frontends")


def fig_system(a):
    """Block diagram of the pipeline with real topic names."""
    fig, ax = plt.subplots(figsize=(FULL, 2.15))
    ax.set(xlim=(-0.5, 100.5), ylim=(-1, 30))
    ax.axis("off")

    def box(x, y, w, h, title, sub, color=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", lw=0.9,
                                    ec=color or MUTED, fc=(*matplotlib.colors.to_rgb(color), 0.08) if color else "white"))
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + w / 2, (y + y + h - 3.4) / 2, sub, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.35)

    def arrow(p, q, text="", dx=0, dy=1.1, ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK, shrinkA=0, shrinkB=0))
        if text:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, ha=ha, va="center", fontsize=6.2,
                    family="monospace", color=MUTED)

    box(0, 17, 15, 11, "Wrist camera", "640×480, 30 Hz\nGazebo sensor")
    box(27, 17, 22, 11, "ibvs_matcher", "ALIKED keypoints\nLightGlue to reference\nMAGSAC++ epipolar check", BLUE)
    box(62, 17, 38, 11, "ibvs_servo", "depth from arm motion → interaction matrix $\\mathbf{L}$\n"
        "robust twist fit → weights $\\mathbf{W}$\n"
        "$\\dot{\\mathbf{q}}=-\\lambda(\\mathbf{W L J})^{+}\\mathbf{W}(\\mathbf{s}-\\mathbf{s}^{*})$ within joint limits", BLUE)
    box(27, 1, 22, 9, "Reference image", "taught once at the goal view\nno CAD model, no markers")
    box(62, 1, 38, 9, "ros2_control + SO-101", "forward position controller, 100 Hz\n5 revolute joints")
    arrow((15, 22.5), (27, 22.5), "image_raw")
    arrow((49, 22.5), (62, 22.5), "matches")
    arrow((38, 10), (38, 17))
    arrow((76, 17), (76, 10), "position commands, 50 Hz", dx=-1, dy=0, ha="right")
    arrow((86, 10), (86, 17), "joint_states", dx=1, dy=0, ha="left")
    ax.plot([62, 55, 55, 7.5, 7.5], [5, 5, -0.8, -0.8, 5], color=INK, lw=0.9, clip_on=False)
    arrow((7.5, 5), (7.5, 17), "camera moves\nwith the arm", dx=1, dy=-1, ha="left")
    save(fig, a.out, "system")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--bags", type=Path, default=Path("results/bags"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_system, fig_convergence, fig_filmstrip, fig_benchmark, fig_robustness, fig_tracking, fig_frontends):
        name = f.__name__[4:]
        if a.only and name not in a.only:
            continue
        try:
            f(a)
        except (FileNotFoundError, IndexError) as e:
            print(f"skipped {name}: {e}")


if __name__ == "__main__":
    main()
