"""Per-cell equivalent-circuit models for the real datasets, fitted on the registered fitting windows only (3.2):
  5S1P   REF 02 (discharge then charge, 0.6 / 1.2 A), start = 100 % (cells charged one by one before REF)
  ELERIX module test "1 C complete discharge/charge + 1,800 s rest", start = 100 % (cells CCCV-charged one by one)
  ESSL2  first 10 cycles present in the file (cycles 4-13); SOC axis = the pack SOC column (no per-cell SOC exists)
Capacity is never fitted: the SOC axis of the fitting window uses the rated capacity (the value both methods start
from). Same model structure as the virtual pack (ecm.py): OCV0(z) + M(z) h - R0(dir) i - two RC, gamma.
OCV0 and M come from the constant-current branches of the window, corrected by R0 and the settled part of the RC
drops (time since the last current change), recomputed inside the least-squares loop. 5S1P (layered oxide): M = 0.
Output: results\\ecm_real\\<dataset>.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecm as E
import real_data as RD

OUT = r"D:\VirtualBMS\results\ecm_real"
PN = ["R0d", "R0c", "R1", "tau1", "R2", "tau2", "gamma"]
LB = np.log([1e-5, 1e-5, 1e-6, 1.0, 1e-6, 60.0, 0.5])
UB = np.log([1.0, 1.0, 1.0, 120.0, 1.0, 3000.0, 2000.0])
SETTLE = 300.0           # s after a current change before a sample counts as a branch sample


def uniform(t, I, V, dt, gap=None):
    """Resample to a uniform grid: interval averages of current and voltages over each grid interval (from the
    integrated signals), so a load that switches faster than the sampling does not misalign current and voltage.
    Record gaps longer than `gap` seconds are treated as rest (zero current); grid points inside a gap get
    valid = False (their voltage is not used)."""
    tg = np.arange(t[0], t[-1] + 1e-9, dt)
    dtt = np.diff(t)
    ing = np.zeros(len(dtt), bool) if gap is None else dtt > gap
    def avg(x, zero_in_gap):
        inc = 0.5 * (x[1:] + x[:-1]) * dtt
        if zero_in_gap:
            inc = np.where(ing, 0.0, inc)
        q = np.r_[0.0, np.cumsum(inc)]
        qg = np.interp(tg, t, q)
        return np.r_[x[0], np.diff(qg) / dt]
    valid = np.ones(len(tg), bool)
    for k in np.where(ing)[0]:
        valid[(tg > t[k] + dt) & (tg < t[k + 1])] = False
    return tg, avg(I, True), np.stack([avg(v, False) for v in V]), valid


def since_change(I, dt, Qn):
    """Time since the last current change; a change = the current leaves a band of 0.1 C around the level held at
    the previous change (measurement noise inside the band does not reset the clock)."""
    s = np.zeros(len(I)); acc = 0.0; ref = I[0]
    for k in range(1, len(I)):
        if abs(I[k] - ref) > 0.1 * Qn:
            acc, ref = 0.0, I[k]
        else:
            acc += dt
        s[k] = acc
    return s


def segments_for(dataset):
    """-> list of fitting segments: dict(I (T,), V (N, T), z (N, T), h0, dt)."""
    info = RD.INFO[dataset]; Qn = info["Qnom"]
    segs = []
    if dataset == "5s1p":
        a, b = RD.load_5s1p("REF_02_Disc"), RD.load_5s1p("REF_02_Char")
        t = np.r_[a["t"], a["t"][-1] + 1.0 + b["t"]]
        I = np.r_[a["I"], b["I"]]; V = np.c_[a["V"], b["V"]]
        tg, Ig, Vg, ok = uniform(t, I, V, 10.0)                 # 10 s averages: the 1.2 A stage switches fast
        z = 1.0 - np.cumsum(np.r_[0.0, Ig[1:]]) * 10.0 / 3600.0 / Qn
        segs.append(dict(I=Ig, V=Vg, valid=ok, z=np.tile(z, (info["N"], 1)), h0=1.0, dt=10.0))
    elif dataset == "elerix":
        e = RD.load_elerix("complete1C")
        tg, Ig, Vg, ok = uniform(e["t"], e["I"], e["V"], 1.0, gap=10.0)
        z = 1.0 - np.cumsum(np.r_[0.0, Ig[1:]]) / 3600.0 / Qn
        segs.append(dict(I=Ig, V=Vg, valid=ok, z=np.tile(z, (info["N"], 1)), h0=1.0, dt=1.0))
    elif dataset == "essl2":
        cyc = RD.load_essl2()[:10]
        assert [c["cycle"] for c in cyc] == list(range(4, 14)), [c["cycle"] for c in cyc]
        for c in cyc:
            tg, Ig, Vg, ok = uniform(c["t"], c["I"], c["V"], 30.0, gap=90.0)
            # SOC axis: the pack SOC column at the cycle start, then coulomb count (the column is quantized to 0.01)
            zg = c["soc"][0] - np.cumsum(np.r_[0.0, Ig[1:]]) * 30.0 / 3600.0 / Qn
            segs.append(dict(I=Ig, V=Vg, valid=ok, z=np.tile(zg, (info["N"], 1)), h0=-1.0, dt=30.0))
    for s in segs:
        s["since"] = since_change(s["I"], s["dt"], Qn)
    return segs


def tables(p, segs, j, Qn, hyst):
    zd, Ud, zc, Uc = [], [], [], []
    for s in segs:
        I, V, z, sc = s["I"], s["V"][j], s["z"][j], s["since"]
        rc_set = p["R1"] * (1 - np.exp(-sc / p["tau1"])) + p["R2"] * (1 - np.exp(-sc / p["tau2"]))
        d = (I > 0.1 * Qn) & (sc >= SETTLE) & s["valid"]
        c = (I < -0.1 * Qn) & (sc >= SETTLE) & s["valid"]
        zd.append(z[d]); Ud.append(V[d] + (p["R0d"] + rc_set[d]) * I[d])
        zc.append(z[c]); Uc.append(V[c] + (p["R0c"] + rc_set[c]) * I[c])
    ud = grid_branch(np.concatenate(zd), np.concatenate(Ud))
    uc = grid_branch(np.concatenate(zc), np.concatenate(Uc))
    for zr, vr, direction in rest_points(segs, j, Qn):
        anchor(ud if direction > 0 else uc, zr, vr, up=direction > 0)
    uc = np.maximum(uc, ud)
    ocv0, M = 0.5 * (uc + ud), 0.5 * (uc - ud)
    if not hyst:
        M = np.zeros_like(M)
    return ocv0, M


REST_MIN, BLEND = 1500.0, 0.03


def rest_points(segs, j, Qn):
    """Last sample of every rest of at least REST_MIN s inside the fitting window: (z, V, direction of the current
    before the rest, +1 discharge / -1 charge). These are direct points of the branch the cell rests on."""
    out = []
    for s in segs:
        I, ok = s["I"], s["valid"]
        rest = (np.abs(I) < 0.02 * Qn) & ok
        k = 0; n = len(I)
        while k < n:
            if not rest[k]:
                k += 1; continue
            a = k
            while k < n and rest[k]:
                k += 1
            b = k - 1
            if (b - a) * s["dt"] >= REST_MIN and a > 0:
                prev = I[:a][np.abs(I[:a]) >= 0.02 * Qn]
                if len(prev):
                    out.append((float(s["z"][j][b]), float(s["V"][j][b]), int(np.sign(prev[-1]))))
    return out


def anchor(u, zr, vr, up):
    """Put the branch through (zr, vr): bins within BLEND on the measured side are blended linearly from the rest
    point to the branch; bins beyond the rest point (the unmeasured end) are shifted by the same offset."""
    zg = E.ZG
    if up:                                    # rest after discharge: measured side is z > zr, unmeasured z < zr
        zb = zr + BLEND
        ub = np.interp(zb, zg, u)
        off = vr - np.interp(zr, zg, u)
        m = (zg >= zr) & (zg <= zb)
        u[m] = vr + (ub - vr) * (zg[m] - zr) / BLEND
        u[zg < zr] += off
    else:                                     # rest after charge: measured side is z < zr
        zb = zr - BLEND
        ub = np.interp(zb, zg, u)
        off = vr - np.interp(zr, zg, u)
        m = (zg <= zr) & (zg >= zb)
        u[m] = vr + (ub - vr) * (zr - zg[m]) / BLEND
        u[zg > zr] += off


def grid_branch(z, U, w=0.05):
    """Branch on the SOC grid: samples averaged in grid bins, linear interpolation inside the measured range,
    straight-line extension outside it (least-squares line through the last `w` of SOC at each end)."""
    dz = E.ZG[1] - E.ZG[0]
    b = np.round((z - E.ZG[0]) / dz).astype(int)
    m = (b >= 0) & (b < len(E.ZG))
    cnt = np.bincount(b[m], minlength=len(E.ZG)); sm = np.bincount(b[m], U[m], minlength=len(E.ZG))
    have = cnt > 0
    zb, ub = E.ZG[have], sm[have] / cnt[have]
    u = np.interp(E.ZG, zb, ub)
    lo, hi = E.ZG < zb[0], E.ZG > zb[-1]
    if lo.any():
        k = zb <= zb[0] + w; a = np.polyfit(zb[k], ub[k], 1) if k.sum() > 1 else (0.0, ub[0])
        u[lo] = np.polyval(a, E.ZG[lo])
    if hi.any():
        k = zb >= zb[-1] - w; a = np.polyfit(zb[k], ub[k], 1) if k.sum() > 1 else (0.0, ub[-1])
        u[hi] = np.polyval(a, E.ZG[hi])
    return u


def sim(p, s, j, Qn, ocv0, M):
    I, z, dt = s["I"], s["z"][j], s["dt"]
    R0 = np.where(I >= 0, p["R0d"], p["R0c"])
    h = E.hyst(I, Qn, p["gamma"], s["h0"], dt)
    v1 = lfilter([p["R1"] * (1 - np.exp(-dt / p["tau1"]))], [1, -np.exp(-dt / p["tau1"])], I)
    v2 = lfilter([p["R2"] * (1 - np.exp(-dt / p["tau2"]))], [1, -np.exp(-dt / p["tau2"])], I)
    return np.interp(z, E.ZG, ocv0) + np.interp(z, E.ZG, M) * h - R0 * I - v1 - v2


def fit_cell(segs, j, Qn, hyst):
    s0 = segs[0]
    k = np.where((np.abs(np.diff(s0["I"])) > 0.2 * Qn))[0]
    r0 = np.median(np.abs([(s0["V"][j][i + 1] - s0["V"][j][i]) / (s0["I"][i + 1] - s0["I"][i]) for i in k])) if len(k) else 0.01
    starts = [np.log([r0, r0, r0 / 2, 20.0, r0 / 2, 600.0, 30.0]),       # three fixed starting points; the
              np.log([r0, r0, r0 / 4, 30.0, 2 * r0, 1500.0, 30.0]),      # lowest final cost is kept
              np.log([r0 / 2, r0 / 2, r0 / 2, 10.0, 3 * r0, 2500.0, 10.0])]

    def res(x):
        p = dict(zip(PN, np.exp(x)))
        ocv0, M = tables(p, segs, j, Qn, hyst)
        return np.concatenate([(sim(p, s, j, Qn, ocv0, M) - s["V"][j])[s["valid"]] for s in segs])

    sols = [least_squares(res, np.clip(x0, LB + 1e-6, UB - 1e-6), bounds=(LB, UB), max_nfev=300) for x0 in starts]
    sol = min(sols, key=lambda s_: s_.cost)
    p = dict(zip(PN, np.exp(sol.x).tolist()))
    ocv0, M = tables(p, segs, j, Qn, hyst)
    e = res(sol.x)
    return dict(params=p, ocv0=ocv0.tolist(), M=M.tolist(), rmse_mV=float(np.sqrt(np.mean(e ** 2)) * 1e3),
                p95_mV=float(np.percentile(np.abs(e), 95) * 1e3), max_mV=float(np.abs(e).max() * 1e3), nfev=int(sol.nfev))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for ds in (sys.argv[1:] or ["5s1p", "elerix", "essl2"]):
        info = RD.INFO[ds]
        segs = segments_for(ds)
        cells = []
        for j in range(info["N"]):
            r = fit_cell(segs, j, info["Qnom"], info["hyst"])
            cells.append(r)
            print(ds, j, f"rmse {r['rmse_mV']:.1f} mV p95 {r['p95_mV']:.1f} max {r['max_mV']:.0f}",
                  {k: round(v, 5) for k, v in r["params"].items()}, flush=True)
        json.dump(dict(dataset=ds, Qnom=info["Qnom"], ZG=E.ZG.tolist(), cells=cells, common_cell=0),
                  open(os.path.join(OUT, ds + ".json"), "w"))
