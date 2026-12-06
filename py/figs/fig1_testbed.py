"""Fig. 1: structure of the virtual BMS testbed as a vertical flowchart (no data).
Centre column: signal chain from the virtual cell down to the evaluation. Right: estimator models (feed the
estimators) and the microcontroller port (dashed group = estimators + decision functions). Left: truth from the same
pack, compared in the evaluation. All connectors are orthogonal (no diagonal arrows); details are in Section 2.
Usage: C:\\Python\\python.exe fig1_testbed.py [out_dir]"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import figcommon as F

OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
FILL, EDGE, ACC, TFILL = "#F2F2F2", "#888888", "#0072B2", "#E8F1F8"
W, H = 4.5, 1.05                       # box size in data units
XL, XC, XR = 2.3, 7.5, 12.7          # column centres
ROW = [12.6, 10.9, 9.2, 7.5, 5.8, 4.1]  # cell, pack, sensor, estimators, decisions, evaluation

BOXES = {
    "cell": (XC, ROW[0], "Virtual LFP cell", "physics-based plant"),
    "pack": (XC, ROW[1], "Series pack", "12 cells, 3 days"),
    "sens": (XC, ROW[2], "Sensor model", "measurement errors"),
    "est": (XC, ROW[3], "Estimators", "per cell or joint"),
    "dec": (XC, ROW[4], "BMS decisions", "SOE, SOP, balancing"),
    "eval": (XC, ROW[5], "Evaluation", "estimate minus truth"),
    "ecm": (XR, ROW[2], "Estimator models", "equivalent circuits"),
    "mcu": (XR, (ROW[3] + ROW[4]) / 2, "Microcontroller", "time and memory"),
    "truth": (XL, ROW[4], "Truth", "same simulated pack"),
}


def box(ax, cx, cy, title, body, fc=FILL):
    ax.add_patch(FancyBboxPatch((cx - W / 2, cy - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=EDGE, lw=0.7, zorder=2))
    ax.text(cx, cy + 0.17, title, ha="center", va="center", fontsize=7, weight="bold", color=F.INK, zorder=3)
    ax.text(cx, cy - 0.24, body, ha="center", va="center", fontsize=6.5, color=F.MUTED, zorder=3)


def path(ax, pts, color=EDGE, ls="-"):
    """Orthogonal connector through the given points; arrow head on the last segment."""
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.9, ls=ls, solid_capstyle="butt", zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0.5, zorder=1))


def main():
    F.style()
    fig, ax = plt.subplots(figsize=(4.9, 3.3))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(3.35, 13.3)
    ax.set_aspect("equal")
    ax.axis("off")
    for k, (cx, cy, t, b) in BOXES.items():
        box(ax, cx, cy, t, b, fc=TFILL if k in ("truth", "eval") else FILL)
    top, bot = lambda y: y + H / 2, lambda y: y - H / 2
    for a, b in zip(ROW[:4], ROW[1:5]):                                     # signal chain
        path(ax, [(XC, bot(a)), (XC, top(b))])
    path(ax, [(XC, bot(ROW[4])), (XC, top(ROW[5]))], color=ACC)             # decisions -> evaluation
    path(ax, [(XR, bot(ROW[2])), (XR, ROW[3] + 0.25), (XC + W / 2, ROW[3] + 0.25)])  # models -> estimators
    # dashed group: estimators and decision functions, ported to the microcontroller
    g0, g1 = bot(ROW[4]) - 0.15, top(ROW[3]) + 0.15
    ax.add_patch(Rectangle((XC - W / 2 - 0.18, g0), W + 0.36, g1 - g0, fill=False, ec=EDGE, lw=0.6,
                           ls=(0, (3, 2)), zorder=1))
    ym = BOXES["mcu"][1]
    path(ax, [(XC + W / 2 + 0.18, ym), (XR - W / 2, ym)], ls=(0, (3, 2)))
    path(ax, [(XC - W / 2, ROW[1]), (XL, ROW[1]), (XL, top(ROW[4]))])       # pack -> truth
    path(ax, [(XL, bot(ROW[4])), (XL, ROW[5]), (XC - W / 2, ROW[5])], color=ACC)  # truth -> evaluation
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_testbed.{ext}"), bbox_inches="tight", pad_inches=0.02)
    print("saved")


if __name__ == "__main__":
    main()
