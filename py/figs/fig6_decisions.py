"""Fig. 6: propagation to BMS decisions.
(a-f) E5 (results\\eval_mm\\test.jsonl): SOE error and balancing-charge error of common current states and of the
shared SOC-error structure as a ratio to independent estimation (median over 10 packs, constant offset);
open = current-error level 0, filled = level 2.
(g, h) SOP absolute error near the ends at level 2 (% of 1 C, times when the true SOP is below its cap; median over
packs of the pack value), no treatment vs zeroing + common current states, estimator with constant series
resistance (E3, results\\eval_v3) and with the SOC- and current-dependent resistance map (E4, results\\eval_v4).
Usage: C:\\Python\\python.exe fig6_decisions.py [out_dir]"""
import json
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figcommon as F

OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
E5 = r"D:\VirtualBMS\results\eval_mm\test.jsonl"
E3 = r"D:\VirtualBMS\results\eval_v3\test.jsonl"
E4 = r"D:\VirtualBMS\results\eval_v4\test.jsonl"
METH = [("common", -0.17, "s"), ("shared", 0.17, "o")]
LVL = [("M0", "M0: no model error"), ("M1", "M1: 3 mV, 20 %"), ("M2", "M2: 6 mV, 30 %")]
XT = ["None\nzero", "None\nidle", "Top\nzero", "Top\nidle", "Bottom\nzero", "Bottom\nidle"]


def sop_abs(path, metric, ci, method, level=2):
    """Median over packs of the pack value (mean over starts of the sign-mean), NaN-safe."""
    acc = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if "error" in r or r["ci"] != ci or r["method"] != method or r["variant"] != "const" or r.get(metric) is None:
            continue
        v = np.asarray(r[metric], float).reshape(5, 2)[level]
        acc[r["k"]].append(np.nanmean(v))
    return float(np.nanmedian([np.nanmean(v) for v in acc.values()])) if acc else np.nan


def ratio_panels(fig, gs):
    rows = F.load(E5)
    axes = []
    for i, (m, ylab) in enumerate((("soe_abs", "SOE error ratio"), ("bal_mae", "Balancing-charge\nerror ratio"))):
        pv = F.pack_values(rows, m, lambda r: (r["level"], r["ci"], r["variant"], r["method"]))
        for j, (lv, ltitle) in enumerate(LVL):
            ax = fig.add_subplot(gs[i, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            F.refs(ax)
            for ci in range(6):
                for meth, dx, mk in METH:
                    r = F.cond_ratio(pv, (lv, ci, "const", meth), (lv, ci, "const", "indep"))
                    x = ci + dx
                    ax.plot([x, x], [r[0], r[2]], color=F.COL[meth], lw=0.8, zorder=2)
                    ax.plot(x, r[0], marker=mk, mfc="none", mec=F.COL[meth], mew=1.0, ms=5.5, ls="none", zorder=4)
                    ax.plot(x, r[2], marker=mk, mfc=F.COL[meth], mec=F.COL[meth], ms=4.2, ls="none", zorder=3)
            ax.set_yscale("log")
            ax.set_ylim(0.25, 2.0)
            ax.set_yticks([0.25, 0.5, 0.8, 1, 2])
            ax.set_yticklabels(["0.25", "0.5", "0.8", "1", "2"])
            ax.minorticks_off()
            F.type_ticks(ax, show=(i == 1))
            ax.set_xlim(-0.6, 5.6)
            lab = "abcdef"[3 * i + j]
            F.panel(ax, lab)
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)


def sop_panels(fig, gs):
    groups = [("sop_c", [(2, "Top, zero parking"), (3, "Top, idle parking")], "g"),
              ("sop_d", [(4, "Bottom, zero parking"), (5, "Bottom, idle parking")], "h")]
    bars = [(E3, "none", F.COL["indep"], False), (E3, "common_zero", F.COL["common_zero"], False),
            (E4, "none", F.COL["indep"], True), (E4, "common_zero", F.COL["common_zero"], True)]
    sub = gs[2, :].subgridspec(1, 2, wspace=0.28)
    for k, (metric, cis, title) in enumerate(groups):
        ax = fig.add_subplot(sub[0, k])
        for g, (ci, glab) in enumerate(cis):
            for b, (path, meth, col, filled) in enumerate(bars):
                v = sop_abs(path, metric, ci, meth)
                x = g + (b - 1.5) * 0.2
                ax.bar(x, v, width=0.18, color=col if filled else "white", edgecolor=col, lw=0.9)
                ax.text(x, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.3, color=F.INK)
        ax.set_xticks(range(len(cis)))
        ax.set_xticklabels([c[1] for c in cis], fontsize=6.8)
        ax.set_ylabel("Absolute error (% of 1 C)")
        F.panel(ax, title)
        ax.grid(axis="y", color=F.GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.set_ylim(0, None)
        ax.margins(y=0.15)


def main():
    F.style()
    fig = plt.figure(figsize=(F.W, 5.9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.45, wspace=0.12)
    ratio_panels(fig, gs)
    sop_panels(fig, gs)
    hs = [Line2D([], [], color=F.COL[m], marker=mk, ls="none", label=F.LAB[m]) for m, _, mk in METH]
    hs += [Line2D([], [], color=F.MUTED, marker="o", mfc="white", ls="none", label="level 0"),
           Line2D([], [], color=F.MUTED, marker="o", ls="none", label="level 2"),
           Patch(fc=F.COL["indep"], ec=F.COL["indep"], label="no treatment"),
           Patch(fc=F.COL["common_zero"], ec=F.COL["common_zero"], label="zeroing + common current states"),
           Patch(fc="white", ec=F.MUTED, label="constant resistance (E3)"),
           Patch(fc=F.MUTED, ec=F.MUTED, label="resistance map (E4)")]
    F.bottom_legend(fig, hs, ncol=2, columnspacing=1.0)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.96, bottom=0.17)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig6_decisions.{ext}"))
    print("saved")


if __name__ == "__main__":
    main()
