"""Fig. 5: cell-model mismatch (E5 = results\\eval_mm\\test.jsonl, re-test 1 test packs; E6 replication on new test
packs = results\\eval_mm2\\test.jsonl, method 'shared' = the E5 method, unchanged settings).
Ratio to independent estimation of common current states and of the shared SOC-error structure, SOC RMSE, constant
offset, condition ratio = median over 10 packs. Open ring = current-error level 0 (drawn over the filled marker when they coincide) (criterion A2),
filled marker = level 2 (criterion A1). Rows: test set; columns: mismatch level M0-M2; x: pack type.
Usage: C:\\Python\\python.exe fig5_mismatch.py [out_dir]"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figcommon as F

SRC = [("Test set 1 (E5)", r"D:\VirtualBMS\results\eval_mm\test.jsonl"),
       ("Test set 2 (E6, new packs)", r"D:\VirtualBMS\results\eval_mm2\test.jsonl")]
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
METH = [("common", -0.17, "s"), ("shared", 0.17, "o")]
LVL = [("M0", "M0: no model error"), ("M1", "M1: 3 mV, 20 %"), ("M2", "M2: 6 mV, 30 %")]
XT = ["None\nzero", "None\nidle", "Top\nzero", "Top\nidle", "Bottom\nzero", "Bottom\nidle"]


def main():
    F.style()
    fig, axes = plt.subplots(2, 3, figsize=(F.W, 4.1), sharex=True, sharey=True)
    for i, (title, path) in enumerate(SRC):
        rows = F.load(path)
        pv = F.pack_values(rows, "soc_rmse", lambda r: (r["level"], r["ci"], r["variant"], r["method"]))
        for j, (lv, ltitle) in enumerate(LVL):
            ax = axes[i, j]
            F.refs(ax)
            for ci in range(6):
                for m, dx, mk in METH:
                    r = F.cond_ratio(pv, (lv, ci, "const", m), (lv, ci, "const", "indep"))
                    x = ci + dx
                    ax.plot([x, x], [r[0], r[2]], color=F.COL[m], lw=0.8, zorder=2)
                    ax.plot(x, r[0], marker=mk, mfc="none", mec=F.COL[m], mew=1.0, ms=6, ls="none", zorder=4)
                    ax.plot(x, r[2], marker=mk, mfc=F.COL[m], mec=F.COL[m], ms=4.5, ls="none", zorder=3)
            ax.set_yscale("log")
            ax.set_ylim(0.3, 2.0)
            ax.set_yticks([0.3, 0.5, 0.8, 1, 1.5, 2])
            ax.set_yticklabels(["0.3", "0.5", "0.8", "1", "1.5", "2"])
            ax.minorticks_off()
            F.type_ticks(ax, show=(i == 1))
            ax.set_xlim(-0.6, 5.6)
            F.panel(ax, "abcdef"[3 * i + j])   # columns M0-M2, described in the caption
            if j == 0:
                ax.set_ylabel(f"{title}\nSOC RMSE ratio to\nindependent estimation")
    hs = [Line2D([], [], color=F.COL[m], marker=mk, ls="none", label=F.LAB[m]) for m, _, mk in METH]
    hs += [Line2D([], [], color=F.MUTED, marker="o", mfc="white", ls="none", label="level 0 (no current error)"),
           Line2D([], [], color=F.MUTED, marker="o", ls="none", label="level 2 (0.5 % offset and gain)")]
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6, h_pad=0.8)
    F.bottom_legend(fig, hs, ncol=2)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig5_mismatch.{ext}"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
