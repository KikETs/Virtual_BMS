"""Fit the LFP virtual cell to UCCS A002 DYN_20_P25 (supplement 1: script1 only; supplement 2 / refit 2: script1-3).
Writes fit_theta.json and fit_log.csv in the current folder."""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L  # noqa: E402

SCRIPTS = os.environ.get("LFP_FIT_SCRIPTS", "1")
SEGS = []   # (t, I, V, soc0, h0, qscale)
# Supplement 8 (REFIT >= 5): each test is simulated with its own CV-to-CV capacity
Q_DYN20 = L.test_capacity("A002_DYN_20_P25.mat") if L.REFIT >= 5 else L.Q_TARGET
QS_DYN20 = Q_DYN20 / L.Q_TARGET
_t1, _i1, _v1 = L.dyn_script("A002_DYN_20_P25.mat", "script1")
SEGS.append((_t1, _i1, _v1, 1.0, 1.0, QS_DYN20))
if "2" in SCRIPTS:
    # Supplement 3: script2 ends at the CV-defined 0 %, so its start SOC is the charge it removes (CC + CV) over Q;
    # only the constant-current part (until the voltage first reaches 2.0 V) is fitted, because a current-driven
    # simulation of a voltage-controlled CV phase is ill-posed when the capacities differ slightly.
    t2, i2, v2 = L.dyn_script("A002_DYN_20_P25.mat", "script2")
    q2 = float(np.sum(np.diff(t2) * i2[1:]) / 3600)
    e2 = int(np.argmax(v2 <= 2.001)) + 1
    SEGS.append((t2[:e2], i2[:e2], v2[:e2], q2 / Q_DYN20, -1.0, QS_DYN20))
if "3" in SCRIPTS:
    t3, i3, v3 = L.dyn_script("A002_DYN_20_P25.mat", "script3")
    e3 = int(np.argmax(v3 >= 3.599)) + 1                      # constant-current part only (see above)
    SEGS.append((t3[:e3], i3[:e3], v3[:e3], 0.0, -1.0, QS_DYN20))
if "c" in SCRIPTS:
    # Supplement 5: the 25 degC C/30 discharge (from full, charge state) and charge (from 0 %, discharge state) of the
    # OCV test, every 30th sample. They also built the OCP branches; held-out end checks use other data.
    import scipy.io as _sio
    _m = _sio.loadmat(os.path.join(L.DATA, "A002_OCV_P25.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    for _s, _soc, _h in ((_m.script1, 1.0, 1.0), (_m.script3, 0.0, -1.0)):
        _k = np.where(_s.step == 2)[0][::30]
        SEGS.append((np.asarray(_s.time[_k], float), -np.asarray(_s.current[_k], float), np.asarray(_s.voltage[_k], float), _soc, _h, 1.0))
T, I, V = _t1, _i1, _v1     # kept for older helper scripts

NAMES = ["Rc", "lkn", "lkp", "lDn", "lDp", "lg_lith", "lg_delith"]
BOUNDS = [(0.0, 0.05), (-1.5, 1.5), (-1.5, 1.5), (-1.0, 1.5), (-1.0, 1.5), (0.0, 3.0), (0.0, 3.0)]
if L.REFIT == 3:
    NAMES += ["y0", "beta"]
    BOUNDS += [(0.70, 0.99), (0.0, 3.0)]
elif L.REFIT >= 4:
    NAMES += ["lcliff"]                 # log10 of the OCV cliff below 0 % SOC [V per 1 % SOC]
    BOUNDS += [(-1.7, 0.3)]
LOG = "fit_log.csv"
PER_SEGMENT = os.environ.get("LFP_PER_SEGMENT", "0") == "1"   # supplement 5: mean of per-segment RMSEs


def theta_of(x):
    th = dict(Rc=x[0], kn=10 ** x[1], kp=10 ** x[2], Dn=10 ** x[3], Dp=10 ** x[4], g_lith=10 ** x[5], g_delith=10 ** x[6])
    if L.REFIT == 3 and len(x) > 7:
        th.update(y0=x[7], beta=x[8])
    elif L.REFIT >= 4 and len(x) > 7:
        th.update(cliff=10 ** x[7])
    return th


def cost(x):
    t0 = time.time()
    se, n, segs = 0.0, 0, []
    try:
        for t, i, v, s0, h0, qs in SEGS:
            Vs = L.simulate(theta_of(x), t, i, soc0=s0, h0=h0, qscale=qs)
            ok = np.isfinite(Vs)
            if L.REFIT >= 3:
                # graded penalty instead of a flat failure: after an early stop (cut-off reached) hold the last voltage
                if ok.any() and not ok.all():
                    Vs[~ok] = Vs[ok][-1]
                    ok = np.isfinite(Vs)
            elif ok.mean() < 0.99:
                raise RuntimeError("early stop")
            se += float(np.sum((Vs[ok] - v[ok]) ** 2))
            n += int(ok.sum())
            segs.append(float(np.sqrt(np.mean((Vs[ok] - v[ok]) ** 2))))
        rmse = float(np.mean(segs)) if PER_SEGMENT else float(np.sqrt(se / n))
    except Exception:
        rmse = 1.0
    with open(LOG, "a") as f:
        f.write(",".join(f"{v:.6g}" for v in x) + f",{rmse:.6g},{time.time() - t0:.1f}\n")
    return rmse


if __name__ == "__main__":
    if not os.path.exists(LOG):
        open(LOG, "w").write(",".join(NAMES) + ",rmse,sec\n")
    x0 = np.array([0.010, 0, 0, 0, 0, np.log10(50), np.log10(50)])
    if os.environ.get("LFP_X0"):
        x0 = np.array(json.load(open(os.environ["LFP_X0"]))["x"])
    if len(x0) > len(BOUNDS):
        x0 = x0[:len(BOUNDS)]
    if len(x0) < len(BOUNDS):
        x0 = np.r_[x0, ([0.90, 1.0] if L.REFIT == 3 else [np.log10(0.3)])][:len(BOUNDS)]
    r = differential_evolution(cost, BOUNDS, x0=x0, popsize=3, maxiter=12, tol=1e-4, seed=20261202, workers=18, updating="deferred", polish=False)
    th = theta_of(r.x)
    json.dump(dict(theta=th, x=list(r.x), rmse_fit=float(r.fun), nfev=int(r.nfev), data=f"A002_DYN_20_P25 scripts {SCRIPTS}"), open("fit_theta.json", "w"), indent=1)
    print("done", r.fun, th)
