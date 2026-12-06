"""Fig. 2: virtual LFP cell check (supplement 4; results\\lfp_cell\\refit2\\check_curves.npz, check_results.json).
(a) C/30 discharge and charge branches at 25 C, measured (UCCS A123 cell A002) and simulated, on the CV-based SOC axis.
(b) simulated minus measured voltage, with the registered limits (10 mV in 10-90 % SOC, 20 mV at the ends).
(c) voltage RMSE of the dynamic tests by temperature; criterion 30 mV at 25 C (held-out DYN_50_P25) and 40 mV for the
usable temperature range. DYN_20_P25 was fitting data.
Usage: C:\\Python\\python.exe fig2_cell.py [out_dir]"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import figcommon as F

D = r"D:\VirtualBMS\results\lfp_cell\refit2"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\yyy25\Desktop\VirtualBMS\manuscript\figures"
CD, CC = "#0072B2", "#D55E00"   # discharge / charge branch


def main():
    F.style()
    d = np.load(os.path.join(D, "check_curves.npz"))
    r = json.load(open(os.path.join(D, "check_results.json")))
    z = d["grid"] * 100
    fig, ax = plt.subplots(1, 3, figsize=(F.W, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    a = ax[0]
    a.plot(z, d["Vd"], color=CD, lw=2.2, alpha=0.35, label="discharge, measured")
    a.plot(z, d["Vsd"], color=CD, lw=0.9, label="discharge, simulated")
    a.plot(z, d["Vc"], color=CC, lw=2.2, alpha=0.35, label="charge, measured")
    a.plot(z, d["Vsc"], color=CC, lw=0.9, ls=(0, (3, 1.5)), label="charge, simulated")
    a.set_ylim(2.9, 3.6)
    a.set_xlabel("SOC (%)")
    a.set_ylabel("Voltage (V)")
    F.panel(a, "a")

    b = ax[1]
    for k, ks, c, ls in (("Vd", "Vsd", CD, "-"), ("Vc", "Vsc", CC, (0, (3, 1.5)))):
        b.plot(z, 1000 * (d[ks] - d[k]), color=c, lw=0.9, ls=ls)
    b.fill_between([10, 90], -10, 10, color=F.GRID, alpha=0.6, lw=0, zorder=0)
    for lo, hi in ((0, 10), (90, 100)):
        b.fill_between([lo, hi], -20, 20, color=F.GRID, alpha=0.35, lw=0, zorder=0)
    b.axhline(0, color=F.MUTED, lw=0.5)
    b.set_ylim(-100, 60)
    b.set_xlabel("SOC (%)")
    b.set_ylabel("Simulated - measured (mV)")
    b.text(50, 13, "limit ±10 mV", ha="center", fontsize=6.5, color=F.MUTED)
    b.text(2, -96, "discharge end: 82 mV RMS\n(limit 20 mV, failed)", fontsize=6.5, color=F.MUTED, va="bottom")
    F.panel(b, "b")

    c = ax[2]
    dyn = sorted(r["dyn"].items(), key=lambda kv: kv[1]["T"])
    for name, v in dyn:
        held = not v["fit_data"]
        c.plot(v["T"], v["rmse_mV"], marker="o" if held else "D", ls="none", ms=4,
               mfc=F.COL["common"] if held else "white", mec=F.COL["common"], mew=0.9)
    c.axhline(30, color=F.MUTED, lw=0.6, ls=(0, (3, 3)))
    c.axhline(40, color=F.MUTED, lw=0.6)
    c.axvspan(5, 45, color=F.GRID, alpha=0.5, lw=0, zorder=0)
    c.set_yscale("log")
    c.set_ylim(4, 700)
    c.set_yticks([5, 10, 30, 40, 100, 500])
    c.set_yticklabels(["5", "10", "30", "40", "100", "500"])
    c.minorticks_off()
    c.set_xlabel("Temperature (°C)")
    c.set_ylabel("Dynamic-test RMSE (mV)")
    c.text(25, 520, "usable 5–45 °C", ha="center", fontsize=6.5, color=F.MUTED)
    F.panel(c, "c")
    hs = a.get_legend_handles_labels()[0]
    hs += [Line2D([], [], marker="o", ls="none", mfc=F.COL["common"], mec=F.COL["common"], label="dynamic test, held out"),
           Line2D([], [], marker="D", ls="none", mfc="white", mec=F.COL["common"], label="dynamic test, fitting data")]
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.0)
    F.bottom_legend(fig, hs, ncol=3, handlelength=1.8)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig2_cell.{ext}"))
    print("saved")


if __name__ == "__main__":
    main()
