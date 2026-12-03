"""Blog figure 2: range geometry schematic: ground range vs slant range vs incidence angle.

A flat-Earth 2D diagram: the satellite as a point above the nadir, the radar
line of sight down to a ground target. θ drawn at the true ~37° mid-swath
Sentinel-1 IW incidence; slant range and altitude to scale (h=693 km,
R=h/cosθ), ground range abbreviated so the picture fits the page.

Run:
    conda run -n geo python scripts/make_fig2_range_geometry.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures", "fig2_range_geometry.png")

FG = "#1f2430"
C_SLANT, C_GROUND, C_NADIR, C_ANGLE = "#E45756", "#54A24B", "#4C78A8", "#B279A2"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": FG,
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "figure.dpi": 150, "axes.grid": False,
})

# --- geometry: altitude h = 1 (scaled later to km), incidence theta ---------
TH = np.radians(37.0)
h = 1.0
S = np.array([0.0, h])            # satellite
N = np.array([0.0, 0.0])          # nadir
T = np.array([h * np.tan(TH), 0.0])   # ground target

fig, ax = plt.subplots(figsize=(8.4, 6.2))
ax.set_axis_off()

# ground
ax.plot([-0.28, 1.42], [0, 0], color="#8a6d3b", lw=3, solid_capstyle="round", zorder=2)
for xx in np.arange(-0.24, 1.42, 0.06):
    ax.plot([xx, xx - 0.03], [0, -0.045], color="#8a6d3b", lw=0.9, zorder=2)
ax.text(1.36, -0.10, "ground", fontsize=11, color="#8a6d3b", style="italic")

# radar beam footprint (thin wedge arriving at the target)
w = 0.05
d = (T - S) / np.linalg.norm(T - S)
p = np.array([-d[1], d[0]])
ax.fill([S[0] - p[0] * w, S[0] + p[0] * w, T[0] + p[0] * w * 0.35, T[0] - p[0] * w * 0.35],
        [S[1] - p[1] * w, S[1] + p[1] * w, T[1] + p[1] * w * 0.35, T[1] - p[1] * w * 0.35],
        color=C_SLANT, alpha=0.13, zorder=1)

# altitude: satellite -> nadir (dashed)
ax.plot([S[0], N[0]], [S[1], N[1]], ls=(0, (4, 3)), color=C_NADIR, lw=1.6, zorder=3)
ax.text(-0.035, h / 2, "altitude  h", fontsize=11.5, color=C_NADIR,
        rotation=90, va="center", ha="center")

# slant range: satellite -> target
ax.plot([S[0], T[0]], [S[1], T[1]], color=C_SLANT, lw=2.4, zorder=4)
mid = 0.5 * (S + T)
ax.text(mid[0] + 0.045, mid[1] + 0.045, "slant range  R", fontsize=13,
        color=C_SLANT, fontweight="bold", rotation=-np.degrees(TH) - 90 + 180,
        rotation_mode="anchor")

# ground range: nadir -> target (double-headed arrow just above ground)
gy = 0.055
ax.add_patch(FancyArrowPatch((N[0], gy), (T[0], gy), arrowstyle="<|-|>",
                             mutation_scale=16, color=C_GROUND, lw=2.0, zorder=4))
ax.text(T[0] / 2, gy + 0.035, "ground range  G", fontsize=13, color=C_GROUND,
        fontweight="bold", ha="center")

# local vertical (normal) at the target
ax.plot([T[0], T[0]], [0, 0.60], ls=(0, (4, 3)), color="#6b7280", lw=1.4, zorder=3)
ax.text(T[0] + 0.018, 0.62, "local vertical", fontsize=10, color="#6b7280")

# incidence angle arc between the normal and the line of sight at T
ang_T_to_S = np.degrees(np.arctan2(S[1] - T[1], S[0] - T[0]))   # ~143 deg
ax.add_patch(Arc(T, 0.40, 0.40, theta1=90, theta2=ang_T_to_S,
                 color=C_ANGLE, lw=2.0))
mid_ang = np.radians(0.5 * (90.0 + ang_T_to_S))
ax.annotate(f"θ = {np.degrees(TH):.0f}°\nincidence angle",
            xy=(T[0] + 0.20 * np.cos(mid_ang), T[1] + 0.20 * np.sin(mid_ang)),
            xytext=(1.02, 0.40), fontsize=12.5, color=C_ANGLE, fontweight="bold",
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=C_ANGLE, lw=1.0), zorder=5)

# satellite
ax.scatter(*S, s=210, color=FG, marker="*", zorder=6)
ax.text(S[0] - 0.03, S[1] + 0.055, "satellite (radar)", fontsize=12.5,
        fontweight="bold", ha="center")

# points
ax.scatter(*N, s=42, color=C_NADIR, zorder=6)
ax.text(N[0] - 0.025, 0.028, "nadir", fontsize=11.5, color=C_NADIR, ha="right")
ax.scatter(*T, s=42, color=C_GROUND, zorder=6)
ax.text(T[0] + 0.022, 0.012, "target", fontsize=11.5, color=C_GROUND)

# right-angle mark at nadir
ax.plot([0.035, 0.035, 0.0], [0.0, 0.035, 0.035], color=C_NADIR, lw=1.0)

ax.text(0.57, -0.19,
        "R = h / cos θ      G = h · tan θ      (flat Earth, vertical beam slice)",
        fontsize=11, color="#6b7280", ha="center", transform=ax.transData)
ax.set_title("SAR range geometry: what the radar actually measures", pad=16)

ax.set_xlim(-0.30, 1.48)
ax.set_ylim(-0.24, 1.24)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)