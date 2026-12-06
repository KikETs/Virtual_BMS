"""Equivalent-circuit model with a SOC- and current-dependent series resistance (re-test 2; ecm.py is left unchanged).

    V = OCV0(z) + M(z) * h - R0(z, |i|) * i - v1 - v2

R0 comes from two tables per (q, r) grid point, one for discharge (i > 0) and one for charge, on SOC knots x C-rate
knots of the pulse map test (char_pulse.py). Each entry is defined so that the model reproduces the plant's voltage
at the end of a 10 s pulse from rest exactly:
    R0(z, c) = (OCV0(z1) + M(z1) h - v1(10 s) - v2(10 s) - V10) / I,   I = c Q, z1 = z - c / 360, h = -1 / +1
with the OCV tables and RC parameters of the model. Outside the knots the tables are held constant (clamped).
The OCV tables (ocv0, M) are taken unchanged from ecm_grid.json; R1, tau1, R2, tau2, gamma are refitted on the same
reference test (char_virtual.py 'ref') with the tables in place of the constant R0d / R0c.
Output: D:\\VirtualBMS\\results\\ecm\\ecm_grid_rmap.json
"""
import glob
import json
import os

import numpy as np
from scipy.optimize import least_squares

import ecm as E

RMAP_PATH = os.path.join(E.ECM_DIR, "ecm_grid_rmap.json")
PN = ["R1", "tau1", "R2", "tau2", "gamma"]


def bilinear(tab, zk, ck, z, c):
    """tab (nz, nc); z, c arrays of equal shape -> value (clamped outside the knots)."""
    zc = np.clip(z, zk[0], zk[-1]); cc = np.clip(c, ck[0], ck[-1])
    iz = np.clip(np.searchsorted(zk, zc) - 1, 0, len(zk) - 2)
    ic = np.clip(np.searchsorted(ck, cc) - 1, 0, len(ck) - 2)
    wz = (zc - zk[iz]) / (zk[iz + 1] - zk[iz]); wc = (cc - ck[ic]) / (ck[ic + 1] - ck[ic])
    return ((1 - wz) * (1 - wc) * tab[iz, ic] + wz * (1 - wc) * tab[iz + 1, ic]
            + (1 - wz) * wc * tab[iz, ic + 1] + wz * wc * tab[iz + 1, ic + 1])


def maps_from_pulses(pd, p, ocv0, M):
    """-> (rd (nZD, nID), rc (nZC, nIC), flags of entries where the solver stopped)."""
    Q = float(pd["Q"])
    out, bad = {}, {}
    for name, h, sg in (("dis", -1.0, 1.0), ("chg", 1.0, -1.0)):
        z, c = pd[name + "_z"], pd[name + "_c"]
        Z, C = np.meshgrid(z, c, indexing="ij")
        I = sg * C * Q
        z1 = Z - I * 10.0 / (3600.0 * Q)
        rc10 = (p["R1"] * (1 - np.exp(-10.0 / p["tau1"])) + p["R2"] * (1 - np.exp(-10.0 / p["tau2"]))) * I
        V10 = pd[name + "_V10"].copy()
        stop = ~np.isfinite(V10)
        V10[stop] = 1.0 if sg > 0 else 4.3                          # solver stopped: bound at the widened cut-off
        pred = E.interp_table(ocv0, z1) + E.interp_table(M, z1) * h - rc10
        out[name] = np.maximum((pred - V10) / I, 1e-4)
        bad[name] = stop
    return out["dis"], out["chg"], bad


def simulate_map(p, rd, rc, knots, i, z, Q, ocv0, M, h0, dt=1.0):
    c = np.abs(i) / Q
    R0 = np.where(i >= 0, bilinear(rd, knots["zd"], knots["cd"], z, c), bilinear(rc, knots["zc"], knots["cc"], z, c))
    h = E.hyst(i, Q, p["gamma"], h0, dt)
    return (E.interp_table(ocv0, z) + E.interp_table(M, z) * h - R0 * i
            - E.rc(i, p["R1"], p["tau1"], dt) - E.rc(i, p["R2"], p["tau2"], dt))


def fit_point(args):
    path, old, ocv0, M = args
    d = np.load(path)
    pd = np.load(path.replace("char_", "pulse_"))
    Q = float(d["Q"])
    i, V, z = d["ref_I"], d["ref_V"], d["ref_z"]
    knots = dict(zd=pd["dis_z"], cd=pd["dis_c"], zc=pd["chg_z"], cc=pd["chg_c"])
    x0 = np.log([max(old[k], 1.1e-5) if k in ("R1", "R2") else old[k] for k in PN])

    def model(x):
        p = dict(zip(PN, np.exp(x)))
        rd, rc, bad = maps_from_pulses(pd, p, ocv0, M)
        return simulate_map(p, rd, rc, knots, i, z, Q, ocv0, M, h0=1.0), rd, rc, bad

    sol = least_squares(lambda x: model(x)[0] - V, x0, method="trf", max_nfev=300,
                        bounds=(np.log([1e-5, 1.0, 1e-5, 60.0, 0.5]), np.log([0.5, 120.0, 0.5, 20000.0, 2000.0])))
    vm, rd, rc, bad = model(sol.x)
    e = vm - V
    p = dict(zip(PN, np.exp(sol.x).tolist()))
    return dict(q=float(d["q"]), r=float(d["r"]), Q=Q, params=p, rd=rd.tolist(), rc=rc.tolist(),
                nbad_dis=int(bad["dis"].sum()), nbad_chg=int(bad["chg"].sum()),
                rmse_mV=float(np.sqrt(np.mean(e ** 2)) * 1e3), max_mV=float(np.abs(e).max() * 1e3),
                old_rmse_mV=old["rmse_mV"], knots={k: v.tolist() for k, v in knots.items()}, nfev=int(sol.nfev))


class ModelBankRMap:
    """As ecm.ModelBank, with the resistance maps; params(q, r) also returns rd_map, rc_map (bilinear in log over
    (q, r)), the knots and Qref (the cell's own capacity of the grid, q * Qnom)."""
    def __init__(self, path=RMAP_PATH):
        g = json.load(open(path))
        self.qg = np.array(sorted({e["q"] for e in g["points"]}))
        self.rg = np.array(sorted({e["r"] for e in g["points"]}))
        nq, nr = len(self.qg), len(self.rg)
        e0 = g["points"][0]
        self.P = np.zeros((nq, nr, len(PN)))
        self.RD = np.zeros((nq, nr) + np.shape(e0["rd"])); self.RC = np.zeros((nq, nr) + np.shape(e0["rc"]))
        for e in g["points"]:
            a, b = int(np.argmin(abs(self.qg - e["q"]))), int(np.argmin(abs(self.rg - e["r"])))
            self.P[a, b] = np.log([e["params"][n] for n in PN])
            self.RD[a, b] = np.log(e["rd"]); self.RC[a, b] = np.log(e["rc"])
        self.knots = {k: np.array(v) for k, v in g["knots"].items()}
        self.ocv0, self.M = np.array(g["ocv0"]), np.array(g["M"])
        self.Qnom = g["Qnom"]

    def params(self, q, r):
        qi = int(np.clip(np.searchsorted(self.qg, q) - 1, 0, len(self.qg) - 2))
        ri = int(np.clip(np.searchsorted(self.rg, r) - 1, 0, len(self.rg) - 2))
        u = float(np.clip((q - self.qg[qi]) / (self.qg[qi + 1] - self.qg[qi]), 0, 1))
        v = float(np.clip((r - self.rg[ri]) / (self.rg[ri + 1] - self.rg[ri]), 0, 1))
        w = lambda A: np.exp((1 - u) * (1 - v) * A[qi, ri] + u * (1 - v) * A[qi + 1, ri] + (1 - u) * v * A[qi, ri + 1]
                             + u * v * A[qi + 1, ri + 1])
        p = dict(zip(PN, w(self.P)))
        rd, rc = w(self.RD), w(self.RC)
        p.update(rd_map=rd, rc_map=rc, knots=self.knots, Qref=q * self.Qnom,
                 R0d=float(bilinear(rd, self.knots["zd"], self.knots["cd"], np.array(0.5), np.array(1.0))),
                 R0c=float(bilinear(rc, self.knots["zc"], self.knots["cc"], np.array(0.5), np.array(1.0))))
        return p


if __name__ == "__main__":
    from multiprocessing import Pool
    g = json.load(open(os.path.join(E.ECM_DIR, "ecm_grid.json")))
    ocv0, M = np.array(g["ocv0"]), np.array(g["M"])
    old = {(round(e["q"], 3), round(e["r"], 2)): dict(e["params"], rmse_mV=e["rmse_mV"]) for e in g["points"]}
    files = sorted(glob.glob(os.path.join(E.ECM_DIR, "char_q*_r*.npz")))
    args = []
    for f in files:
        d = np.load(f)
        args.append((f, old[(round(float(d["q"]), 3), round(float(d["r"]), 2))], ocv0, M))
    with Pool(int(os.environ.get("NWORK", "20"))) as pool:
        pts = pool.map(fit_point, args)
    for p in sorted(pts, key=lambda e: (e["q"], e["r"])):
        pr = p["params"]
        print(f"q {p['q']:.3f} r {p['r']:.2f}  rmse {p['rmse_mV']:5.1f} (old {p['old_rmse_mV']:5.1f}) max {p['max_mV']:6.1f}  "
              + " ".join(f"{k} {pr[k]:.4g}" for k in PN) + f"  stopped d/c {p['nbad_dis']}/{p['nbad_chg']}  nfev {p['nfev']}", flush=True)
    out = dict(points=[{k: v for k, v in p.items() if k != "knots"} for p in pts], knots=pts[0]["knots"],
               ocv0=g["ocv0"], M=g["M"], Qnom=g["Qnom"])
    json.dump(out, open(RMAP_PATH, "w"))
    print("written", RMAP_PATH)
