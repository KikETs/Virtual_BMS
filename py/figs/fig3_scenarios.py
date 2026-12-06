"""Fig. 3: operating scenarios of the re-test packs (results\\packs_v3\\test, pack p0 of each type; same cells and
trips for both parking currents). Top: true cell SOC (band = min-max over the 12 cells, line = mean) for zero
parking current, and the mean for idle parking current (dashed). Bottom: pack current of the zero-parking pack
(positive = discharge, in C-rate of the nominal 2.5906 Ah). Columns: end visits.
Usage: C:\\Python\\python.exe fig3_scenarios.py [out_dir]"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figcommon as F

D = r"D:\VirtualBMS\results\packs_v3\test"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
CN = 2.5906
COLS = [("none", "a"), ("top", "b"), ("bottom", "c")]   # no end visits / daily full charge / daily cut-off
BAND, LINE = "#BBBBBB", "#222222"


def load(ends, park):
    d = np.load(os.path.join(D, f"test_{ends}_{park}_p0.npz"))
    return d["t"] / 3600, d["z"] * 100, d["I"] / CN, d["phase"]


def main():
    F.style()
    fig, ax = plt.subplots(2, 3, figsize=(F.W, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for j, (ends, title) in enumerate(COLS):
        t, z, i, ph = load(ends, "zero")
        ti, zi, _, _ = load(ends, "idle")
        a = ax[0, j]
        a.fill_between(t, z.min(0), z.max(0), color=BAND, lw=0, label="cell range, zero parking")
        a.plot(t, z.mean(0), color=LINE, lw=0.8, label="mean, zero parking")
        a.plot(ti, zi.mean(0), color=LINE, lw=0.8, ls=(0, (2.5, 1.5)), label="mean, idle parking")
        a.set_ylim(0, 100)
        F.panel(a, title)
        a.grid(axis="y", color=F.GRID, lw=0.4)
        b = ax[1, j]
        b.plot(t, i, color=LINE, lw=0.4)
        b.axhline(0, color=F.MUTED, lw=0.5)
        b.set_ylim(-1.2, 3.2)
        b.set_xlabel("Time (h)")
        b.set_xlim(0, 72)
        b.set_xticks([0, 24, 48, 72])
        if j == 0:
            a.set_ylabel("True SOC (%)")
            b.set_ylabel("Pack current (C)")
    hs = [Patch(color=BAND, label="cell range, zero parking"),
          Line2D([], [], color=LINE, lw=0.8, label="cell mean, zero parking"),
          Line2D([], [], color=LINE, lw=0.8, ls=(0, (2.5, 1.5)), label="cell mean, idle parking (0.002 C)")]
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.4)
    F.bottom_legend(fig, hs, ncol=3)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig3_scenarios.{ext}"))
    print("saved")


if __name__ == "__main__":
    main()
