"""Integrity checks for generated virtual-pack files (supplement 11 rerun).

For each file:
- time: non-decreasing; count of zero steps (phase boundaries) and their placement
- limits: Vmax by phase, Vmin at drive; samples above 3.605 V outside the CC end sample
- charge consistency: true SOC z versus z rebuilt from the stored currents (pack current + balancing current).
  Interpolated phases (drive, rest, CC, partial charge) use the trapezoid rule; CV samples hold the current over
  the preceding 10 s step (step-held). The largest mismatch per cell, in % SOC, is reported.
- events: discharge cut-offs must sit at a sample with min cell voltage <= 2.5 V; charge ends must follow CV.
- sanity: NaN, z range, final time >= 72 h.
usage: python check_packs.py [glob]
"""
import glob
import json
import os
import sys

import numpy as np


def rebuild_z(t, I, B, ph, z0, Q):
    cur = I[None, :] + B                       # cell current, A (> 0 discharge)
    dt = np.diff(t)
    cv = ph[1:] == "charge_cv"
    trap = 0.5 * (cur[:, 1:] + cur[:, :-1]) * dt
    hold = cur[:, 1:] * dt
    dq = np.where(cv[None, :], hold, trap) / 3600.0
    return z0[:, None] - np.c_[np.zeros(len(Q)), np.cumsum(dq, axis=1)] / Q[:, None]


def check(f):
    d = np.load(f, allow_pickle=False)
    t, I, B, V, z, Q, ph = d["t"], d["I"].astype(float), d["B"].astype(float), d["V"].astype(float), d["z"].astype(float), d["Q"], d["phase"]
    ev = json.loads(str(d["events"]))
    meta = json.loads(str(d["meta"]))
    out = {}
    dt = np.diff(t)
    out["t_end_h"] = t[-1] / 3600
    out["neg_dt"] = int((dt < 0).sum())
    out["zero_dt"] = int((dt == 0).sum())
    bnd = np.where(ph[1:] != ph[:-1])[0]
    out["zero_dt_not_at_boundary"] = int(len(set(np.where(dt == 0)[0]) - set(bnd)))
    out["nan"] = int(np.isnan(V).sum() + np.isnan(z).sum())
    vmax = V.max(0)
    # CC end samples (last sample of each CC block) may overshoot by < 1 s of charging
    cc = np.where(ph == "charge_cc")[0]
    ccend = set(cc[np.r_[np.diff(cc) > 1, True]]) if len(cc) else set()
    over = [k for k in np.where(vmax > 3.605)[0] if k not in ccend]
    out["over_3605_nonCCend"] = len(over)
    out["vmax"] = float(vmax.max())
    out["vmin"] = float(V.min())
    out["vmax_drive"] = float(vmax[ph == "drive"].max()) if (ph == "drive").any() else np.nan
    out["vmax_cv"] = float(vmax[ph == "charge_cv"].max()) if (ph == "charge_cv").any() else np.nan
    zr = rebuild_z(t, I, B, ph, np.asarray(meta["soc0"]), Q)
    out["z_mismatch_pct"] = float(np.abs(zr - z).max() * 100)
    out["z_min"], out["z_max"] = float(z.min()), float(z.max())
    fc = 0
    for e in ev:
        if e["kind"] == "discharge_cutoff":
            k = int(np.argmin(np.abs(t - e["t"])))
            if V[:, k].min() > 2.5 + 1e-6:
                fc += 1
    out["false_cutoff"] = fc
    kinds = [e["kind"] for e in ev]
    out["n_cut"] = kinds.count("discharge_cutoff")
    out["n_chg_end"] = kinds.count("charge_end")
    out["n_regen_off"] = kinds.count("regen_off")
    # partial charges that ended at the charge voltage (end event not written to the event list)
    pc = np.where(ph == "charge_partial")[0]
    pend = pc[np.r_[np.diff(pc) > 1, True]] if len(pc) else []
    out["partial_hit_3p6"] = int(sum(vmax[k] >= 3.6 for k in pend))
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else r"D:\VirtualBMS\results\packs\*\*.npz"))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    rows = []
    for f in files:
        try:
            r = check(f)
        except Exception as e:                    # noqa: BLE001
            r = {"error": repr(e)}
        rows.append((os.path.basename(f), r))
    keys = ["t_end_h", "neg_dt", "zero_dt_not_at_boundary", "nan", "over_3605_nonCCend", "vmax", "vmin", "vmax_drive",
            "vmax_cv", "z_mismatch_pct", "z_min", "z_max", "false_cutoff", "n_cut", "n_chg_end", "n_regen_off", "partial_hit_3p6"]
    for name, r in rows:
        if "error" in r:
            print(name, r["error"]); continue
        print(name, " ".join(f"{k}={r[k]:.4g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys))
    good = [r for _, r in rows if "error" not in r]
    if good:
        print("---- worst over", len(good), "files")
        for k in ("neg_dt", "zero_dt_not_at_boundary", "nan", "over_3605_nonCCend", "false_cutoff"):
            print(f"{k}: max {max(r[k] for r in good)}")
        print(f"vmax {max(r['vmax'] for r in good):.4f}  vmin {min(r['vmin'] for r in good):.4f}  vmax_drive {np.nanmax([r['vmax_drive'] for r in good]):.4f}  "
              f"vmax_cv {np.nanmax([r['vmax_cv'] for r in good]):.4f}  z_mismatch {max(r['z_mismatch_pct'] for r in good):.4f} %  "
              f"t_end min {min(r['t_end_h'] for r in good):.1f} h")
