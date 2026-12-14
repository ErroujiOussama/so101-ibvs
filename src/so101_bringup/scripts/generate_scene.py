#!/usr/bin/env python3
"""Generate the textures and SDF of the tabletop target.

All artwork is procedural and seeded, so the scene is reproducible and free of
third-party image licences.  Usage: python3 generate_scene.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "models" / "target_scene"
TEX = OUT / "materials"


def canvas(w_m, h_m, color, px_per_m=4200):
    fig = plt.figure(figsize=(w_m * px_per_m / 100, h_m * px_per_m / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_m)
    ax.set_ylim(0, h_m)
    ax.axis("off")
    fig.patch.set_facecolor(color)
    return fig, ax


def save(fig, name):
    fig.savefig(TEX / f"{name}.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def topo_map(w, h, rng):
    """Contour map: many distinctive, non-repeating corners."""
    fig, ax = canvas(w, h, "#efe9dc")
    x, y = np.meshgrid(np.linspace(0, w, 400), np.linspace(0, h, 300))
    z = sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s ** 2)
            for a, cx, cy, s in zip(rng.uniform(-1, 1.5, 26), rng.uniform(0, w, 26),
                                    rng.uniform(0, h, 26), rng.uniform(0.02, 0.07, 26)))
    ax.contourf(x, y, z, 14, cmap="YlGnBu", alpha=0.55)
    ax.contour(x, y, z, 26, colors="#3c5a52", linewidths=0.9)
    for gx in np.arange(0, w, 0.04):
        ax.axvline(gx, color="#8d8778", lw=0.6)
    for gy in np.arange(0, h, 0.04):
        ax.axhline(gy, color="#8d8778", lw=0.6)
    route = np.cumsum(rng.normal([0.0125, 0.002], 0.011, (34, 2)), 0) + [0.01, h * 0.35]
    ax.plot(*route.T, color="#c8442b", lw=3.5)
    for i, (px, py) in enumerate(rng.uniform([0.015, 0.015], [w - 0.03, h - 0.015], (34, 2))):
        ax.plot(px, py, rng.choice(["^", "s", "o", "D"]), ms=rng.uniform(5, 10),
                color=rng.choice(["#c8442b", "#1d2b36", "#2d6da3"]))
        ax.text(px + 0.004, py + 0.002, f"{chr(65 + i % 26)}{rng.integers(100, 999)}", fontsize=11,
                color="#1d2b36", weight="bold")
    save(fig, "map")


def book(name, title, sub, w, h, bg, fg, rng):
    fig, ax = canvas(w, h, bg)
    for _ in range(26):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h * 0.62), rng.uniform(0.003, 0.018)
        ax.add_patch(plt.Circle((cx, cy), r, fc=rng.choice(fg), ec="#141414", lw=1.2,
                                alpha=rng.uniform(0.6, 1)))
    for _ in range(14):
        p = rng.uniform([0, 0], [w, h * 0.62], (3, 2)) * 0.35 + rng.uniform([0, 0], [w * .65, h * .4])
        ax.add_patch(plt.Polygon(p, fc=rng.choice(fg), ec="#141414", lw=1.0))
    ax.text(w * 0.07, h * 0.86, title, fontsize=w * 300, weight="bold", color=fg[0], va="center")
    ax.text(w * 0.07, h * 0.73, sub, fontsize=w * 130, color=fg[1], va="center")
    save(fig, name)


def label(name, w, h, rng):
    fig, ax = canvas(w, h, "#c69c6d")
    ax.add_patch(plt.Rectangle((w * .08, h * .1), w * .84, h * .8, fc="#fbfbf7", ec="#222", lw=2))
    x = w * .13
    while x < w * .75:
        b = rng.uniform(0.0004, 0.0018)
        ax.add_patch(plt.Rectangle((x, h * .16), b, h * .24, fc="#111"))
        x += b + rng.uniform(0.0004, 0.0016)
    for i in range(5):
        ax.text(w * .13, h * (.82 - i * .085),
                "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789 "), 18)),
                fontsize=w * 130, family="monospace", weight="bold", color="#111", va="center")
    ax.add_patch(plt.Polygon([[w * .78, h * .2], [w * .9, h * .2], [w * .84, h * .36]], fc="#d9402b"))
    save(fig, name)


def wood(rng):
    fig, ax = canvas(0.3, 0.2, "#8c7459")
    for _ in range(170):
        y0 = rng.uniform(0, .2)
        x = np.linspace(0, .3, 40)
        ax.plot(x, y0 + 0.0012 * np.sin(x * rng.uniform(10, 40) + rng.uniform(0, 6)),
                color=rng.choice(["#7d664c", "#967d60", "#84694d"]), lw=rng.uniform(.5, 3), alpha=.5)
    save(fig, "wood")


def visual(name, pose, geom, tex):
    mat = (f"<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1"
           f"</specular><pbr><metal><albedo_map>materials/{tex}.png</albedo_map>"
           f"<roughness>0.9</roughness><metalness>0.0</metalness></metal></pbr></material>")
    return (f'      <visual name="{name}">\n        <pose>{pose}</pose>\n'
            f"        <geometry>{geom}</geometry>\n        {mat}\n      </visual>\n")


def box(x, y, z):
    return f"<box><size>{x} {y} {z}</size></box>"


def main():
    TEX.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    topo_map(0.34, 0.26, rng)
    book("book_a", "SERVO", "what the eye tells the hand", .10, .13, "#17324d", ["#f2b134", "#e8e4d8", "#d9532b"], rng)
    book("book_b", "J⁺e", "notes on moving arms", .08, .10, "#e9e2d0", ["#a32020", "#1d3b36", "#e08a1e"], rng)
    label("parcel", .09, .07, rng)
    wood(rng)
    # Model frame: centre of the map on the table plane, +X away from the arm.
    # Gazebo maps the image x axis of a box top to -Y, so the artwork reads upright
    # from the arm when the box is (height, width, thickness).
    vis = (visual("map", "0 0 0.0015 0 0 0", box(.26, .34, .003), "map")
           + visual("book_a", "0.045 0.075 0.018 0 0 0.25", box(.13, .10, .030), "book_a")
           + visual("book_b", "-0.035 -0.085 0.0255 0 0 -0.35", box(.10, .08, .045), "book_b")
           + visual("parcel", "0.07 -0.05 0.038 0 0 0.5", box(.07, .09, .070), "parcel"))
    (OUT / "model.sdf").write_text(
        '<?xml version="1.0"?>\n<sdf version="1.9">\n  <model name="target_scene">\n'
        f'    <static>true</static>\n    <link name="link">\n{vis}    </link>\n  </model>\n</sdf>\n')
    (OUT / "model.config").write_text(
        '<?xml version="1.0"?>\n<model>\n  <name>target_scene</name>\n  <version>1.0</version>\n'
        '  <sdf version="1.9">model.sdf</sdf>\n'
        '  <description>Textured tabletop target, generated by scripts/generate_scene.py</description>\n</model>\n')


if __name__ == "__main__":
    main()
