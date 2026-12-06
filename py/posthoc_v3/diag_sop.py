"""Post-hoc diagnosis of the discharge SOP error in bottom-daily packs (and charge SOP in top-daily packs).
At each non-capped SOP evaluation time in the window, level 0 (no current error), method 'none':
  truth, estimate, estimate with the true SOC substituted (other filter states kept), true min-cell SOC, phase,
  time since the last discharge cut-off / charge end. Same window and seeds as eval_v3 test (set 0, const)."""
import json, os, sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V
import eval_b as EB
import ecm as E, eval_core as EC, eval_virtual as EV, decisions as DC

sel = json.load(open(os.path.join(V.OUT, "selected_r2.json")))
which = sys.argv[1] if len(sys.argv) > 1 else "bottom_zero"
key = "dis" if which.startswith("bottom") else "chg"
rows = []
for k in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    ci = [f"{a}_{b}" for a, b in V.BV.TYPES].index(which)
    path = os.path.join(V.BV.OUT, "test", f"test_{which}_p{k}.npz")
    bank = E.ModelBank(); pk = EC.load_pack(path)
    s = 0; bases = V.TEST_BASES
    seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0]); w = EV.window(pk, t0)
    a = int(np.searchsorted(pk["t"], t0)); R = len(EV.RUNS); Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
    var_path = EB.offset_path(w["t"] - w["t"][0], "const", Cn, vseed)
    ia, ii, Vm, Ba = EB.measured(w, Cn, seed, var_path)
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, "accurate", R, z0, Q0, tune=sel["none"]["cfg"])
    cut, top = EC.event_flags(w)
    dd = np.load(path[:-4] + "_dec.npz"); t = w["t"]; Cref = float(np.mean(pk["Q"]))
    sop_at = {int(i) - a: j for j, i in enumerate(dd["sop_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
    ev_t = {"dis": [e["t"] for e in pk["events"] if e["kind"] == "discharge_cutoff"],
            "chg": [e["t"] for e in pk["events"] if e["kind"] != "discharge_cutoff"]}[key]
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
        if kk in sop_at:
            j = sop_at[kk]
            tru = dd["sop_dis" if key == "dis" else "sop_chg"][j]; cap = 5.0 if key == "dis" else 2.0
            if tru >= cap * Cref * (1 - 1e-9):
                continue
            st = DC.state(f)
            est = DC.sop(st, Cref)[0 if key == "dis" else 1][0]
            st2 = dict(st); st2["z"] = np.broadcast_to(w["z"][:, kk], st["z"].shape).copy()
            est2 = DC.sop(st2, Cref)[0 if key == "dis" else 1][0]
            past = [x for x in ev_t if x <= t[kk]]
            rows.append(dict(p=k, h=round((t[kk] - pk["t"][0]) / 3600, 2), phase=str(w["phase"][kk]),
                             zmin=round(float(w["z"][:, kk].min()), 3), zmax=round(float(w["z"][:, kk].max()), 3),
                             zest_lim=round(float(st["z"][0, np.argmin(w["z"][:, kk]) if key == "dis" else np.argmax(w["z"][:, kk])]), 3),
                             since_h=round((t[kk] - past[-1]) / 3600, 2) if past else None,
                             vmin=round(float(w["V"][:, kk].min()), 3), vmax=round(float(w["V"][:, kk].max()), 3),
                             tru=round(tru / Cref, 2), est=round(est / Cref, 2), est_truez=round(est2 / Cref, 2)))
for r in rows:
    print(r)
a = np.array([[r["tru"], r["est"], r["est_truez"]] for r in rows])
print(f"n={len(a)} mean |est-tru| {np.mean(abs(a[:,1]-a[:,0]))*100:.0f} % C, with true z {np.mean(abs(a[:,2]-a[:,0]))*100:.0f} % C")
