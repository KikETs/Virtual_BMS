"""Fig. 4: treatment of common current errors (experiment E3 = re-test 1, results\\eval_v3\\test.jsonl).
Ratio of each treatment to no treatment (same per-cell estimator), condition ratio = median over 10 packs,
by pack type (columns), metric (rows: SOC RMSE, SOE error) and current-error level (x); offset constant (solid)
or random walk (dashed). Claims H1-H4 refer to the marked panels.
Usage: C:\\Python\\python.exe fig4_treatments.py [out_dir]"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figcommon as F

SRC = r"D:\VirtualBMS\results\eval_v3\test.jsonl"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
TREATS = ["zero", "common", "common_zero"]
MARK = dict(zero="o", common="s", common_zero="^")
CLAIMS = {("none", "zero"): "H1, H4", ("none", "idle"): "H3", ("top", "zero"): "H2", ("top", "idle"): "H2"}


def main():
    F.style()
    rows = F.load(SRC)
    metrics = [("soc_rmse", "SOC RMSE ratio"), ("soe_abs", "SOE error ratio")]
    pvs = {m: F.pack_values(rows, m, lambda r: (r["ci"], r["variant"], r["method"])) for m, _ in metrics}
    fig, axes = plt.subplots(2, 6, figsize=(F.W, 3.55), sharex=True, sharey=True)
    for i, (m, ylab) in enumerate(metrics):
        for ci, typ in enumerate(F.TYPES):
            ax = axes[i, ci]
            F.refs(ax)
            for t in TREATS:
                for var, ls, fc in (("const", "-", F.COL[t]), ("rw", (0, (2.5, 1.5)), "white")):
                    r = F.cond_ratio(pvs[m], (ci, var, t), (ci, var, "none"))
                    if r is None:
                        continue
                    ax.plot(range(5), r, ls=ls, color=F.COL[t], marker=MARK[t], mfc=fc, mec=F.COL[t], mew=0.8)
            ax.set_yscale("log")
            ax.set_ylim(0.25, 2.0)
            ax.set_yticks([0.25, 0.5, 0.8, 1, 2])
            ax.set_yticklabels(["0.25", "0.5", "0.8", "1", "2"])
            ax.minorticks_off()
            ax.set_xticks(range(5))
            F.panel(ax, "abcdefghijkl"[6 * i + ci])   # columns = F.TYPES order, described in the caption
            if i == 0:
                if typ in CLAIMS:
                    ax.text(0.04, 0.04, CLAIMS[typ], transform=ax.transAxes, fontsize=6.5, color=F.MUTED)
            if ci == 0:
                ax.set_ylabel(ylab)
    hs = [Line2D([], [], color=F.COL[t], marker=MARK[t], label=F.LAB[t]) for t in TREATS]
    hs += [Line2D([], [], color=F.MUTED, ls="-", label="constant offset"),
           Line2D([], [], color=F.MUTED, ls=(0, (2.5, 1.5)), marker="o", mfc="white", label="random-walk offset")]
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.3, h_pad=0.6)
    fig.text(0.5, 0.195, "Common current-error level (Table 2)", ha="center", va="top", fontsize=7.5)
    F.bottom_legend(fig, hs, ncol=2, handlelength=2.2)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig4_treatments.{ext}"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
