"""Reference (characterization) tests on the virtual LFP cell, for fitting the estimators' equivalent-circuit models.

A per-cell "accurate model" needs the cell's own reference test. Cells differ by capacity scale q (electrode area)
and resistance scale r, so the test is simulated on a grid of (q, r) and the fitted parameters are interpolated to
each pack cell. All currents are in C-rate of the cell under test (x Q), positive = discharge, 1 s samples.

Tests per grid point:
- c30_dis: C/30 discharge from SOC 1 (discharge hysteresis state) until the plant stops (1.5 V)
- c30_chg: C/30 charge from SOC 0 (charge hysteresis state) until the plant stops (4.0 V)
- ref: 0.1 SOC discharge, two drive pieces (tuning pool, Mixed5 / Mixed6, regeneration clipped at 1 C) with a
  0.5 C charge between them, then pulse tests (1 C discharge 10 s, 0.75 C charge 10 s) every 0.1 SOC down to 0.1,
  a 0.5 C charge to 0.5 and one more pulse pair (charge-side hysteresis).
Output: D:\\VirtualBMS\\results\\ecm\\char_q{q}_r{r}.npz
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = r"D:\VirtualBMS\results\ecm"
QG = [0.85, 0.925, 1.0, 1.075, 1.15]
RG = [0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.45, 1.7]


def ref_profile():
    import scenarios as SC
    pool = SC.drive_pool("tune")
    rest = lambda s: np.zeros(int(s))
    segs = [rest(600), np.full(720, 0.5), rest(1800)]                       # SOC 1 -> 0.9
    segs += [np.maximum(SC.shape(pool["Mixed5"][:3600], 0.5), -1.0), rest(1800)]
    segs += [np.full(1800, -0.5), rest(1800)]
    segs += [np.maximum(SC.shape(pool["Mixed6"][:1800], 0.5), -1.0), rest(1800)]
    c = np.concatenate(segs)
    z = 1.0 - np.cumsum(c) / 3600.0
    zc = z[-1]
    pulse = lambda: [np.full(10, 1.0), rest(40), np.full(10, -0.75), rest(40)]
    hp = []
    # step down to the next multiple of 0.1, then pulse every 0.1 down to 0.1
    first = np.floor(zc * 10) / 10
    hp += [np.full(int(round((zc - first) * 3600)), 1.0), rest(1800)]
    zz = first
    while zz > 0.1 + 1e-9:
        hp += pulse() + [np.full(360, 1.0), rest(1800)]
        zz -= 0.1
    hp += pulse() + [np.full(2880, -0.5), rest(1800)] + pulse() + [rest(600)]   # 0.1 -> 0.5 by charge
    return np.concatenate([c] + hp)


def run_point(qr):
    import plant as P
    q, r = qr
    path = os.path.join(OUT, f"char_q{q:.3f}_r{r:.2f}.npz")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    out = {}
    for name, soc0, h0, cr in (("c30_dis", 1.0, -1.0, 1 / 30), ("c30_chg", 0.0, 1.0, -1 / 30)):
        cell = P.Cell(soc0=soc0, h0=h0, qscale=q, rscale=r)
        t = np.arange(0, 34 * 3600, 10.0)
        o = cell.run(t, np.full(len(t), cr * cell.Q))
        k = ~np.isnan(o["V"])
        out[name + "_t"], out[name + "_I"], out[name + "_V"], out[name + "_z"] = t[k], np.full(k.sum(), cr * cell.Q), o["V"][k], o["z"][k]
    cell = P.Cell(soc0=1.0, h0=1.0, qscale=q, rscale=r)
    c = ref_profile()
    t = np.arange(len(c), dtype=float)
    o = cell.run(t, c * cell.Q)
    if np.isnan(o["V"]).any():
        raise RuntimeError(f"ref test stopped early at q={q}, r={r}: {np.argmax(np.isnan(o['V']))} s")
    out.update(ref_t=t, ref_I=c * cell.Q, ref_V=o["V"], ref_z=o["z"], Q=cell.Q, q=q, r=r)
    np.savez_compressed(path, **out)
    return path, time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pts = [(q, r) for q in QG for r in RG]
    extra = os.environ.get("CHAR_EXTRA")          # "q,r;q,r" off-grid points for the interpolation check
    if extra:
        pts = [tuple(float(x) for x in p.split(",")) for p in extra.split(";")]
    with Pool(int(os.environ.get("NWORK", "6"))) as pool:
        for p, s in pool.imap_unordered(run_point, pts):
            print(f"{s:6.0f}s {os.path.basename(p)}", flush=True)
