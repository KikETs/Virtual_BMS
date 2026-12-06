"""Held-out end metrics (supplement 5/6 definitions) for a given model version, plus a post-hoc shape diagnostic.
Usage: set LFP_REFIT, run with the fit_theta.json path. Prints JSON."""
import json
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L  # noqa: E402

th = json.load(open(sys.argv[1]))["theta"]
out = {"refit": L.REFIT}
m50 = sio.loadmat(os.path.join(L.DATA, "A002_DYN_50_P25.mat"), squeeze_me=True, struct_as_record=False)["DYNData"]
for nm, s, cut, soc_fn in (("DYN50_script2_CC", m50.script2, lambda v: v <= 2.001, None), ("DYN50_script3_CC", m50.script3, lambda v: v >= 3.599, 0.0)):
    t, i, v = np.asarray(s.time, float), np.asarray(s.current, float), np.asarray(s.voltage, float)
    keep = np.r_[True, np.diff(t) > 0]
    t, i, v = t[keep], i[keep], v[keep]
    q50 = L.test_capacity("A002_DYN_50_P25.mat") if (L.REFIT >= 5 or L.QSCALE_ON) else L.Q_TARGET
    soc0 = float(np.sum(np.diff(t) * i[1:]) / 3600) / q50 if soc_fn is None else soc_fn
    e = int(np.argmax(cut(v))) + 1
    Vs = L.simulate(th, t[:e], i[:e], soc0=soc0, h0=-1.0, qscale=q50 / L.Q_TARGET)
    ok = np.isfinite(Vs)
    err = (Vs[ok] - v[:e][ok]) * 1000
    n10 = max(1, len(err) // 10)
    out[nm] = dict(rmse_mV=float(np.sqrt(np.mean(err ** 2))), rmse_first90_mV=float(np.sqrt(np.mean(err[:-n10] ** 2))), rmse_last10_mV=float(np.sqrt(np.mean(err[-n10:] ** 2))))
for temp, T_c in (("P15", 15.0), ("P35", 35.0)):
    c = L.c30_cv(temp)
    g, Q = c["grid"], c["Q"]
    td = np.arange(0, 34 * 3600, 30.0)
    Vs = L.simulate(th, td, np.full(len(td), c["Id"]), soc0=1.0, h0=1.0, T_c=T_c, qscale=(Q / L.Q_TARGET if (L.REFIT >= 5 or L.QSCALE_ON) else 1.0))
    fin = np.isfinite(Vs)
    reached = bool((Vs[fin] < 2.0).any())
    okd = fin & (Vs >= 2.0)
    ah = c["Id"] * td[okd] / 3600
    # registered definition: both on this test's CV-defined SOC axis
    zs = 1 - ah / Q
    Vsg = np.interp(g, zs[::-1], Vs[okd][::-1], left=np.nan, right=np.nan)
    k = (g <= 0.1) & np.isfinite(Vsg) & np.isfinite(c["Vd"])
    reg = dict(end_rms_mV=float(np.sqrt(np.mean((Vsg[k] - c["Vd"][k]) ** 2)) * 1000), coverage_gap_soc=float(zs[-1] - c["zd_end"]) if reached else None)
    # post-hoc diagnostic: each curve normalised by its own charge to 2.0 V (removes test-to-test capacity differences)
    m = sio.loadmat(os.path.join(L.DATA, f"A002_OCV_{temp}.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    a = np.where(m.script1.step == 2)[0]
    zm = 1 - (m.script1.disAh[a] - m.script1.disAh[a][0]) / (m.script1.disAh[a][-1] - m.script1.disAh[a][0])
    Vm = np.interp(g, zm[::-1], m.script1.voltage[a][::-1])
    if reached:
        zo = 1 - ah / ah[-1]
        Vo = np.interp(g, zo[::-1], Vs[okd][::-1])
        kk = g <= 0.1
        diag = dict(own_norm_end_rms_mV=float(np.sqrt(np.mean((Vo[kk] - Vm[kk]) ** 2)) * 1000), sim_capacity_to_2V_Ah=float(ah[-1]),
                    meas_capacity_to_2V_Ah=float(m.script1.disAh[a][-1] - m.script1.disAh[a][0]))
    else:
        diag = dict(own_norm_end_rms_mV=None, sim_capacity_to_2V_Ah=None)
    out[f"C30_{temp}"] = dict(registered=reg, posthoc=diag, reached_2V=reached)
print(json.dumps(out, indent=1))
