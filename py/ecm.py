"""Equivalent-circuit cell model used by every estimator (same structure for all methods).

    V = OCV0(z) + M(z) * h - R0 * i - v1 - v2            (i > 0 discharge, A)
    z_k  = z_{k-1} - i_k * dt / (3600 * Q)
    v_jk = a_j * v_{j,k-1} + R_j * (1 - a_j) * i_k,      a_j = exp(-dt / tau_j)
    h_k  = A_k * h_{k-1} - (1 - A_k) * sign(i_k),        A_k = exp(-|i_k| * gamma * dt / (3600 * Q))
h = +1 on the charge branch, -1 on the discharge branch. OCV0 and M come from the C/30 branches of the reference
test (mean and half gap), on the SOC axis of the test (coulomb count from full).
Parameters are stored per (q, r) grid point in normalized form so a cell of capacity scale q is described by
R [Ohm] directly (fitted at that q) and tau [s]; interpolation over (q, r) gives the per-cell accurate model.
"""
import glob
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

ECM_DIR = r"D:\VirtualBMS\results\ecm"
ZG = np.round(np.arange(-0.05, 1.0501, 0.005), 4)       # SOC grid of the OCV tables
PNAMES = ["R0d", "R0c", "R1", "tau1", "R2", "tau2", "gamma"]


# ---------------------------------------------------------------- OCV tables from the C/30 branches
def branch_tables(d, R0d, R0c):
    """IR-corrected branches on ZG: U_dis = V + R0d*I (I > 0), U_chg = V - R0c*|I|. Outside the measured range the
    branch is extended with its end slope (only matters below the cut-off voltages)."""
    zd, Ud = d["c30_dis_z"], d["c30_dis_V"] + R0d * d["c30_dis_I"]
    zc, Uc = d["c30_chg_z"], d["c30_chg_V"] + R0c * d["c30_chg_I"]          # I < 0 on charge
    def on_grid(z, U):
        o = np.argsort(z)
        z, U = z[o], U[o]
        u = np.interp(ZG, z, U)
        lo, hi = ZG < z[0], ZG > z[-1]
        if lo.any():
            s = (U[min(20, len(U) - 1)] - U[0]) / max(z[min(20, len(U) - 1)] - z[0], 1e-6)
            u[lo] = U[0] + s * (ZG[lo] - z[0])
        if hi.any():
            s = (U[-1] - U[max(-21, -len(U))]) / max(z[-1] - z[max(-21, -len(U))], 1e-6)
            u[hi] = U[-1] + s * (ZG[hi] - z[-1])
        return u
    ud, uc = on_grid(zd, Ud), on_grid(zc, Uc)
    uc = np.maximum(uc, ud)                                               # charge branch above discharge branch
    return 0.5 * (uc + ud), 0.5 * (uc - ud)


def interp_table(tab, z):
    return np.interp(z, ZG, tab)


def slope_table(tab):
    return np.gradient(tab, ZG)


# ---------------------------------------------------------------- model simulation (known current, known z)
def hyst(i, Q, gamma, h0, dt=1.0):
    A = np.exp(-np.abs(i) * gamma * dt / (3600.0 * Q))
    s = np.sign(i)
    h = np.empty(len(i))
    hk = h0
    for k in range(len(i)):
        hk = A[k] * hk - (1.0 - A[k]) * s[k]
        h[k] = hk
    return h


def rc(i, R, tau, dt=1.0):
    a = np.exp(-dt / tau)
    return lfilter([R * (1 - a)], [1.0, -a], i)


def simulate(p, i, z, Q, ocv0, M, h0, dt=1.0):
    R0 = np.where(i >= 0, p["R0d"], p["R0c"])
    h = hyst(i, Q, p["gamma"], h0, dt)
    return interp_table(ocv0, z) + interp_table(M, z) * h - R0 * i - rc(i, p["R1"], p["tau1"], dt) - rc(i, p["R2"], p["tau2"], dt)


# ---------------------------------------------------------------- fit one grid point
def fit_point(path):
    d = np.load(path)
    Q = float(d["Q"])
    i, V, z = d["ref_I"], d["ref_V"], d["ref_z"]
    # first R0 guess from the first pulse onset (rest -> 1 C)
    k = np.where((i[1:] > 0.9 * Q) & (np.abs(i[:-1]) < 1e-9))[0]
    r0 = float(np.median([(V[j] - V[j + 1]) / (i[j + 1] - i[j]) for j in k])) if len(k) else 0.03
    x0 = np.array([np.log(r0), np.log(r0), np.log(0.01), np.log(20.0), np.log(0.01), np.log(600.0), np.log(30.0)])

    def model(x):
        p = dict(zip(PNAMES, np.exp(x)))
        ocv0, M = branch_tables(d, p["R0d"], p["R0c"])
        return simulate(p, i, z, Q, ocv0, M, h0=1.0), ocv0, M

    def res(x):
        return model(x)[0] - V

    sol = least_squares(res, x0, method="trf", x_scale=1.0, max_nfev=400,
                        bounds=(np.log([1e-4, 1e-4, 1e-5, 1.0, 1e-5, 60.0, 0.5]), np.log([0.5, 0.5, 0.5, 120.0, 0.5, 20000.0, 2000.0])))
    p = dict(zip(PNAMES, np.exp(sol.x).tolist()))
    vm, ocv0, M = model(sol.x)
    e = vm - V
    return dict(q=float(d["q"]), r=float(d["r"]), Q=Q, params=p, rmse_mV=float(np.sqrt(np.mean(e ** 2)) * 1e3),
                max_mV=float(np.abs(e).max() * 1e3), ocv0=ocv0.tolist(), M=M.tolist(), nfev=int(sol.nfev))


# ---------------------------------------------------------------- per-cell accurate model by interpolation
class ModelBank:
    """Fitted grid; params(q, r) gives bilinear interpolation of log parameters; OCV tables averaged over the grid
    (they hardly depend on q, r; the spread is reported by ecm_fit)."""
    def __init__(self, path=os.path.join(ECM_DIR, "ecm_grid.json")):
        g = json.load(open(path))
        self.qg = np.array(sorted({e["q"] for e in g["points"]}))
        self.rg = np.array(sorted({e["r"] for e in g["points"]}))
        self.P = np.zeros((len(self.qg), len(self.rg), len(PNAMES)))
        for e in g["points"]:
            a, b = int(np.argmin(abs(self.qg - e["q"]))), int(np.argmin(abs(self.rg - e["r"])))
            self.P[a, b] = np.log([e["params"][n] for n in PNAMES])
        self.ocv0, self.M = np.array(g["ocv0"]), np.array(g["M"])
        self.Qnom = g["Qnom"]

    def params(self, q, r):
        qi = np.clip(np.searchsorted(self.qg, q) - 1, 0, len(self.qg) - 2)
        ri = np.clip(np.searchsorted(self.rg, r) - 1, 0, len(self.rg) - 2)
        u = np.clip((q - self.qg[qi]) / (self.qg[qi + 1] - self.qg[qi]), 0, 1)
        v = np.clip((r - self.rg[ri]) / (self.rg[ri + 1] - self.rg[ri]), 0, 1)
        P = self.P
        lp = ((1 - u) * (1 - v) * P[qi, ri] + u * (1 - v) * P[qi + 1, ri] + (1 - u) * v * P[qi, ri + 1] + u * v * P[qi + 1, ri + 1])
        return dict(zip(PNAMES, np.exp(lp)))
