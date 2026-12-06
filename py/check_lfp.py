"""Fidelity checks of the fitted LFP virtual cell (design 3.1 + supplement 1). Uses fit_theta.json. Writes check_results.json."""
import glob
import json
import os
import re

import numpy as np
import scipy.io as sio

import sys; sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L

th = json.load(open("fit_theta.json"))["theta"]
out = {"theta": th}

# (ga)(na)(da): C/30 discharge from full (h0 = +1, after charge) and C/30 charge from empty (h0 = -1, after discharge)
grid, Vd, Vc, Id, Ic, Qd, Qc = L.c30_branches("P25")
tdis = np.arange(0, 32 * 3600, 30.0)
Vs_d = L.simulate(th, tdis, np.full(len(tdis), Id), soc0=1.0, h0=1.0)
ok = np.isfinite(Vs_d) & (Vs_d > 2.0)
ah = Id * tdis[ok] / 3600
zsd = 1 - ah / ah[-1]
Vsd = np.interp(grid, zsd[::-1], Vs_d[ok][::-1])
Vs_c = L.simulate(th, tdis, np.full(len(tdis), -Ic), soc0=0.0, h0=-1.0)
ok = np.isfinite(Vs_c) & (Vs_c < 3.6)
ah = Ic * tdis[ok] / 3600
zsc = ah / ah[-1]
Vsc = np.interp(grid, zsc, Vs_c[ok])
mid = (grid >= 0.1) & (grid <= 0.9)
end = ~mid
rms = lambda a, b, m: float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) * 1000)
out["ga_mid_dis_mV"], out["ga_mid_chg_mV"] = rms(Vsd, Vd, mid), rms(Vsc, Vc, mid)
out["na_end_dis_mV"], out["na_end_chg_mV"] = rms(Vsd, Vd, end), rms(Vsc, Vc, end)
hm = (np.interp(0.5, grid, Vc) - np.interp(0.5, grid, Vd)) / 2
hs = (np.interp(0.5, grid, Vsc) - np.interp(0.5, grid, Vsd)) / 2
out["da_halfgap50_meas_mV"], out["da_halfgap50_sim_mV"], out["da_ratio"] = hm * 1000, hs * 1000, hs / hm
out["sim_capacity_dis_Ah"] = float(Id * tdis[np.isfinite(Vs_d) & (Vs_d > 2.0)][-1] / 3600)

if L.REFIT >= 2:
    # Supplement 3: measured and simulated curves on the same CV-defined SOC axis (no own-branch normalisation).
    c = L.c30_cv("P25")
    g, Q = c["grid"], c["Q"]
    Vd_m, Vc_m = c["Vd"], c["Vc"]
    okd = np.isfinite(Vs_d) & (Vs_d >= 2.0)
    zs_d = 1 - c["Id"] * tdis[okd] / 3600 / Q
    Vsd = np.interp(g, zs_d[::-1], Vs_d[okd][::-1], left=np.nan, right=np.nan)
    okc = np.isfinite(Vs_c) & (Vs_c <= 3.6)
    zs_c = c["Ic"] * tdis[okc] / 3600 / Q
    Vsc = np.interp(g, zs_c, Vs_c[okc], left=np.nan, right=np.nan)
    def rms2(a, b, m):
        k = m & np.isfinite(a) & np.isfinite(b)
        return float(np.sqrt(np.mean((a[k] - b[k]) ** 2)) * 1000)
    mid = (g >= 0.1) & (g <= 0.9)
    out["ga_mid_dis_mV"], out["ga_mid_chg_mV"] = rms2(Vsd, Vd_m, mid), rms2(Vsc, Vc_m, mid)
    out["na_end_dis_mV"], out["na_end_chg_mV"] = rms2(Vsd, Vd_m, ~mid), rms2(Vsc, Vc_m, ~mid)
    reached_d = bool((Vs_d[np.isfinite(Vs_d)] < 2.0).any())          # review 2: within the 32 h horizon?
    out["sim_reached_2V_C30_25"] = reached_d
    out["coverage_gap_dis_soc"] = float(zs_d[-1] - c["zd_end"]) if reached_d else None   # > 0: simulation reaches 2.0 V earlier
    out["coverage_gap_chg_soc"] = float(c["zc_end"] - zs_c[-1])     # > 0: simulation reaches 3.6 V earlier
    hm = (np.interp(0.5, g, Vc_m) - np.interp(0.5, g, Vd_m)) / 2
    hs = (np.interp(0.5, g, Vsc) - np.interp(0.5, g, Vsd)) / 2
    out["da_halfgap50_meas_mV"], out["da_halfgap50_sim_mV"], out["da_ratio"] = hm * 1000, hs * 1000, hs / hm
    grid, Vd, Vc = g, Vd_m, Vc_m

# (ra): DYN_50_P25 script1 (not used in the fit); other temperatures; UDDS_P25 (supplementary)
dyn = {}
for f in sorted(glob.glob(os.path.join(L.DATA, "A002_DYN_*_*.mat"))):
    name = os.path.basename(f)
    T_c = (1 if "_P" in name else -1) * int(re.search(r"_[PN](\d+)\.mat", name).group(1))
    t, I, V = L.dyn_script(name)
    try:
        qs = L.test_capacity(name) / L.Q_TARGET if L.REFIT >= 5 else 1.0   # supplement 8
        Vs = L.simulate(th, t, I, soc0=1.0, h0=1.0, T_c=T_c, qscale=qs)
        okm = np.isfinite(Vs)
        dyn[name] = dict(T=T_c, rmse_mV=float(np.sqrt(np.mean((Vs[okm] - V[okm]) ** 2)) * 1000), valid=float(okm.mean()), fit_data=(name == "A002_DYN_20_P25.mat"))
    except Exception as e:
        dyn[name] = dict(T=T_c, error=str(e)[:200])
    print(name, dyn[name], flush=True)
out["dyn"] = dyn
out["ra_DYN_50_P25_mV"] = dyn.get("A002_DYN_50_P25.mat", {}).get("rmse_mV")

d = sio.loadmat(os.path.join(L.DATA, "A002_UDDS_P25.mat"), squeeze_me=True, struct_as_record=False)["Data"]
t, I, V = np.asarray(d.time, float), np.asarray(d.current, float), np.asarray(d.voltage, float)
keep = np.r_[True, np.diff(t) > 0]
t, I, V = t[keep], I[keep], V[keep]
sgn = -1.0 if np.corrcoef(I[1:], np.diff(V))[0, 1] > 0 else 1.0   # make discharge positive
try:
    Vs = L.simulate(th, t, sgn * I, soc0=1.0, h0=1.0, T_c=25.0)
    okm = np.isfinite(Vs)
    out["udds_P25"] = dict(sign=sgn, rmse_mV=float(np.sqrt(np.mean((Vs[okm] - V[okm]) ** 2)) * 1000), valid=float(okm.mean()), note="start assumed full (V0 3.58 V after charge)")
except Exception as e:
    out["udds_P25"] = dict(error=str(e)[:200])

if L.REFIT >= 3:
    # Supplement 5: held-out end checks (data not used in building or fitting the cell)
    ho = {}
    m50 = sio.loadmat(os.path.join(L.DATA, "A002_DYN_50_P25.mat"), squeeze_me=True, struct_as_record=False)["DYNData"]
    s2, s3 = m50.script2, m50.script3
    for nm, s, cut, soc_fn, h0 in (("DYN50_script2_CC", s2, lambda v: v <= 2.001, None, -1.0), ("DYN50_script3_CC", s3, lambda v: v >= 3.599, 0.0, -1.0)):
        t = np.asarray(s.time, float); i = np.asarray(s.current, float); v = np.asarray(s.voltage, float)
        keep = np.r_[True, np.diff(t) > 0]; t, i, v = t[keep], i[keep], v[keep]
        q50 = L.test_capacity("A002_DYN_50_P25.mat") if L.REFIT >= 5 else L.Q_TARGET   # supplement 8
        soc0 = float(np.sum(np.diff(t) * i[1:]) / 3600) / q50 if soc_fn is None else soc_fn
        assert cut(v).any(), f"{nm}: end voltage never reached"
        e = int(np.argmax(cut(v))) + 1
        Vs = L.simulate(th, t[:e], i[:e], soc0=soc0, h0=h0, qscale=q50 / L.Q_TARGET)
        okm = np.isfinite(Vs)
        ho[nm] = dict(soc0=soc0, rmse_mV=float(np.sqrt(np.mean((Vs[okm] - v[:e][okm]) ** 2)) * 1000), valid=float(okm.mean()))
    for temp, T_c in (("P15", 15.0), ("P35", 35.0)):
        c = L.c30_cv(temp)
        g, Q = c["grid"], c["Q"]
        td = np.arange(0, 34 * 3600, 30.0)
        Vs = L.simulate(th, td, np.full(len(td), c["Id"]), soc0=1.0, h0=1.0, T_c=T_c, qscale=(Q / L.Q_TARGET if L.REFIT >= 5 else 1.0))
        okd = np.isfinite(Vs) & (Vs >= 2.0)
        zs = 1 - c["Id"] * td[okd] / 3600 / Q
        Vsg = np.interp(g, zs[::-1], Vs[okd][::-1], left=np.nan, right=np.nan)
        k = (g <= 0.1) & np.isfinite(Vsg) & np.isfinite(c["Vd"])
        reached = bool((Vs[np.isfinite(Vs)] < 2.0).any())
        ho[f"C30_dis_end_{temp}"] = dict(end_rms_mV=float(np.sqrt(np.mean((Vsg[k] - c["Vd"][k]) ** 2)) * 1000),
                                       coverage_gap_soc=float(zs[-1] - c["zd_end"]) if reached else None, reached_2V=reached)
    out["heldout_end"] = ho
    out["pass_heldout"] = dict(
        dyn50_scripts=bool(all(ho[n]["rmse_mV"] <= 30 for n in ("DYN50_script2_CC", "DYN50_script3_CC"))),
        c30_ends=bool(all(ho[n]["end_rms_mV"] <= 20 and ho[n]["coverage_gap_soc"] is not None and abs(ho[n]["coverage_gap_soc"]) <= 0.01
                          for n in ("C30_dis_end_P15", "C30_dis_end_P35"))))
    print("held-out:", json.dumps(ho), flush=True)

out["pass"] = dict(
    ga=bool(out["ga_mid_dis_mV"] <= 10 and out["ga_mid_chg_mV"] <= 10),
    na=bool(out["na_end_dis_mV"] <= 20 and out["na_end_chg_mV"] <= 20
            and out.get("coverage_gap_dis_soc", 0.0) is not None and abs(out.get("coverage_gap_dis_soc", 0.0)) <= 0.01
            and abs(out.get("coverage_gap_chg_soc", 0.0)) <= 0.01),
    da=bool(0.7 <= out["da_ratio"] <= 1.3),
    ra=bool(out["ra_DYN_50_P25_mV"] is not None and out["ra_DYN_50_P25_mV"] <= 30),
    usable_temperatures=sorted({v["T"] for v in dyn.values() if "rmse_mV" in v and v["rmse_mV"] <= 40}))
json.dump(out, open("check_results.json", "w"), indent=1)
np.savez("check_curves.npz", grid=grid, Vd=Vd, Vc=Vc, Vsd=Vsd, Vsc=Vsc)
print(json.dumps({k: v for k, v in out.items() if k not in ("dyn",)}, indent=1))
