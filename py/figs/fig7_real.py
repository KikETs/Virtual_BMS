"""Fig. 7: real-data checks (supplement 43, results\\eval_real_mm\\rows.jsonl; M2 settings from the virtual tuning).
(a, b) ELERIX LFP module (5 x 50 Ah): per-cell SOC RMSE, median over 60 random starts of the sign-mean, by
current-error level, for the SoC 70-30 % cycling test and the WLTC test.
(c) ESSL2 LFP pack (15 x 105 Ah): pack capacity error at 1,166 charge-end events (median over events of the sign-mean).
Usage: C:\\Python\\python.exe fig7_real.py [out_dir]"""
import json
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import figcommon as F

SRC = r"D:\VirtualBMS\results\eval_real_mm\rows.jsonl"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
METH = [("indep", "D"), ("common", "s"), ("shared", "o")]


def main():
    F.style()
    rows = [r for r in (json.loads(l) for l in open(SRC)) if "error" not in r]
    eler = defaultdict(list)
    essl = {}
    for r in rows:
        if r["ds"] == "elerix":
            eler[(r["key"], r["method"])].append(np.asarray(r["soc_rmse"], float).reshape(5, 2).mean(1))
        else:
            essl[r["method"]] = np.array([np.asarray(e, float).reshape(5, 2).mean(1) for e in r["pack_q_err"]])
    keys = sorted({k for k, _ in eler})
    fig, ax = plt.subplots(1, 3, figsize=(F.W, 2.35))
    panels = [(k, "ab"[i], "Cell SOC RMSE (%)") for i, k in enumerate(keys)]   # keys: SoC70_30, WLTC
    for i, (k, title, ylab) in enumerate(panels):
        a = ax[i]
        for m, mk in METH:
            v = np.median(np.array(eler[(k, m)]), 0)
            a.plot(range(5), v, color=F.COL[m], marker=mk, ms=4, lw=1.1)
        F.panel(a, title)
        a.set_ylabel(ylab)
    a = ax[2]
    for m, mk in METH:
        a.plot(range(5), np.median(essl[m], 0), color=F.COL[m], marker=mk, ms=4, lw=1.1)
    n = len(next(iter(essl.values())))
    F.panel(a, "c")
    print("ESSL2 charge-end events:", n)
    a.set_ylabel("Pack capacity error (%)")
    for a in ax:
        a.set_xticks(range(5))
        a.set_xlabel("Current-error level")
        a.grid(axis="y", color=F.GRID, lw=0.4)
        top = max(l.get_ydata().max() for l in a.get_lines())
        a.set_ylim(0, top * 1.18)
    hs = [Line2D([], [], color=F.COL[m], marker=mk, label=F.LAB[m]) for m, mk in METH]
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0)
    F.bottom_legend(fig, hs, ncol=3)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig7_real.{ext}"))
    for (k, m), v in sorted(eler.items()):
        print(k, m, np.median(np.array(v), 0).round(2))
    for m, v in essl.items():
        print("essl2", m, np.median(v, 0).round(2), np.mean(v, 0).round(2))


if __name__ == "__main__":
    main()
