"""Pulse map reference test on the virtual LFP cell (re-test 2, SOC-dependent resistance; development before registration).

For every (q, r) grid point of char_virtual.py: 10 s constant-current pulses from rest (equilibrium at SOC z) on
  discharge: z in ZD x C-rate in ID (discharge hysteresis branch, h0 = -1)
  charge   : z in ZC x C-rate in IC (charge hysteresis branch, h0 = +1)
with the plant cut-offs widened to 1.0 / 4.3 V (as truth_dec.py), so the 10 s voltage is defined wherever the solver
runs. SOC is the plant SOC (coulomb count from full of the cell's own capacity), as in the other reference tests.
Output: D:\\VirtualBMS\\results\\ecm\\pulse_q{q}_r{r}.npz with dis_V0, dis_V10 (ZD x ID), chg_V0, chg_V10 (ZC x IC); NaN
where the solver stopped.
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
ZD = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
ID = [0.5, 1.0, 2.0, 3.0, 5.0]
ZC = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
IC = [0.5, 1.0, 2.0]


def pulse(cell, I):
    import pybamm
    import plant as P
    pv = cell.values(); pv["Current function [A]"] = float(I)
    pv["Lower voltage cut-off [V]"] = 1.0; pv["Upper voltage cut-off [V]"] = 4.3
    t = np.arange(0.0, 10.001, 1.0)
    try:
        sol = pybamm.Simulation(pybamm.lithium_ion.SPMe(P.L.MODEL_OPTIONS), parameter_values=pv,
                                solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8)).solve(t_eval=t, t_interp=t)
        v = sol["Voltage [V]"].entries
        return (float(v[0]), float(v[-1])) if len(v) == len(t) else (float(v[0]), np.nan)
    except Exception:
        return np.nan, np.nan


def run_point(qr):
    import plant as P
    q, r = qr
    path = os.path.join(OUT, f"pulse_q{q:.3f}_r{r:.2f}.npz")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    out = {}
    for name, zs, cs, h0, sg in (("dis", ZD, ID, -1.0, 1.0), ("chg", ZC, IC, 1.0, -1.0)):
        V0 = np.full((len(zs), len(cs)), np.nan); V10 = V0.copy()
        for a, z in enumerate(zs):
            for b, c in enumerate(cs):
                cell = P.Cell(soc0=z, h0=h0, qscale=q, rscale=r)
                V0[a, b], V10[a, b] = pulse(cell, sg * c * cell.Q)
        out[name + "_V0"], out[name + "_V10"] = V0, V10
        out[name + "_z"], out[name + "_c"] = np.array(zs), np.array(cs)
    out["Q"] = P.Cell(soc0=0.5, qscale=q, rscale=r).Q; out["q"] = q; out["r"] = r
    np.savez_compressed(path, **out)
    return path, time.time() - t0


if __name__ == "__main__":
    pts = [(q, r) for q in QG for r in RG]
    with Pool(int(os.environ.get("NWORK", "20"))) as pool:
        for p, s in pool.imap_unordered(run_point, pts):
            print(f"{s:6.0f}s {os.path.basename(p)}", flush=True)
