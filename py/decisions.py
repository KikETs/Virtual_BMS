"""BMS decisions from an estimator's state (supplement 25), with the estimator's own cell model.
  SOP: max 10 s discharge (<= 5 C) / charge (<= 2 C) pack current keeping every cell within [2.5, 3.6] V; bisection to
       1 % C per run and cell, pack value = minimum over cells (same definition as truth_dec.py).
  SOE: 0.5 C constant-current discharge (same current in A as the truth) until the first cell reaches 2.5 V;
       pack energy = I * sum_j int V_j dt (10 s steps).
  Balancing (top alignment): D_j = (1 - z_j) Q_j, dQ_j = max_k D_k - D_j.
"""
import numpy as np

import estimators as ES

VMIN, VMAX = 2.5, 3.6


def state(f):
    """-> dict of arrays (R, N): z, h, v1, v2, R0d, R0c, R1, t1, R2, t2, gam, Q and the tables object."""
    if isinstance(f, ES.MeanDiff):
        m = f.mean
        R, N = f.dz.shape
        run = lambda a: np.broadcast_to(np.asarray(a, float).reshape(R, -1)[:, :1], (R, N))      # per-run values
        par = lambda a: np.full((R, N), float(np.asarray(a).reshape(-1)[0]))                   # mean-cell parameter
        rs = m.rs[:, :1] + f.dr
        return dict(z=f.soc(), h=run(m.x[:, 1]), v1=run(m.v1), v2=run(m.v2), R0d=f.R0d * rs, R0c=f.R0c * rs,
                    R1=par(m.R1), t1=par(m.t1), R2=par(m.R2), t2=par(m.t2), gam=par(m.gam), Q=f.Q, T=f.T)
    N = f.N
    out = dict(z=f.x[:, :N], h=f.x[:, N:2 * N], v1=f.v1, v2=f.v2, R0d=f.R0d0 * f.rs, R0c=f.R0c0 * f.rs,
               R1=f.R1, t1=f.t1, R2=f.R2, t2=f.t2, gam=f.gam, Q=f.Q, T=f.T)
    if getattr(f, "rmap", None) is not None:                     # re-test 2: R0(z, |i|) tables x R0 scale
        out.update(rmap=f.rmap, rs=f.rs)
    return out


def _v_after(st, I, dt):
    """Cell voltages after dt seconds of constant current I (R, N) from the state (ECM, exact for constant current)."""
    z = st["z"] - I * dt / (3600.0 * st["Q"])
    A = np.exp(-np.abs(I) * st["gam"] * dt / (3600.0 * st["Q"]))
    h = A * st["h"] - (1 - A) * np.sign(I)
    a1, a2 = np.exp(-dt / st["t1"]), np.exp(-dt / st["t2"])
    v1 = a1 * st["v1"] + st["R1"] * (1 - a1) * I
    v2 = a2 * st["v2"] + st["R2"] * (1 - a2) * I
    U, M, _, _ = st["T"].f(z)
    if st.get("rmap") is not None:          # table value at the pulse start SOC and the pulse current (as built)
        R0 = st["rmap"].eval(st["z"], I)[0] * st["rs"]
    else:
        R0 = np.where(I >= 0, st["R0d"], st["R0c"])
    return U + M * h - R0 * I - v1 - v2


def sop(st, C):
    """-> (sop_dis (R,), sop_chg (R,)) in A."""
    out = []
    for sgn, hi0, ok in ((1.0, 5.0 * C, lambda v: v >= VMIN), (-1.0, 2.0 * C, lambda v: v <= VMAX)):
        shp = st["z"].shape
        lo = np.zeros(shp); hi = np.full(shp, hi0)
        full = ok(_v_after(st, sgn * hi, 10.0))
        while np.any(hi - lo > 0.01 * C):
            mid = 0.5 * (lo + hi)
            good = ok(_v_after(st, sgn * mid, 10.0))
            lo = np.where(good, mid, lo); hi = np.where(good, hi, mid)
        cell = np.where(full, hi0, lo)
        out.append(cell.min(axis=1))
    return out[0], out[1]


def soe(st, I, dt=10.0, tmax=4 * 3600.0):
    """-> pack energy (R,) in Wh for a constant discharge current I (A)."""
    s = {k: (np.array(v, float, copy=True) if k not in ("T", "rmap") else v) for k, v in st.items()}
    R = s["z"].shape[0]
    E = np.zeros(R); alive = np.ones(R, bool)
    for _ in range(int(tmax / dt)):
        V = _v_after(s, np.full(s["z"].shape, I), dt)
        stop = (V <= VMIN).any(axis=1)
        E += np.where(alive & ~stop, I * V.sum(axis=1) * dt / 3600.0, 0.0)
        alive &= ~stop
        if not alive.any():
            break
        # advance the state by dt at current I
        Q = s["Q"]
        A = np.exp(-I * s["gam"] * dt / (3600.0 * Q))
        s["h"] = A * s["h"] - (1 - A)
        a1, a2 = np.exp(-dt / s["t1"]), np.exp(-dt / s["t2"])
        s["v1"] = a1 * s["v1"] + s["R1"] * (1 - a1) * I
        s["v2"] = a2 * s["v2"] + s["R2"] * (1 - a2) * I
        s["z"] = s["z"] - I * dt / (3600.0 * Q)
    return E


def balancing(z, Q):
    D = (1.0 - z) * Q
    return D.max(axis=-1, keepdims=True) - D
