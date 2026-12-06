"""Development check of the resistance-map cell model on TUNING packs only (no test pack is touched).
At every non-capped SOP time of the tuning packs (bottom: discharge, top: charge), the SOP predicted by the cell model
with the TRUE SOC of every cell (other states from the 'none' filter at level 0) for the old model (constant R0) and the
map model; also the estimate itself (filter SOC). Reports mean |error| in % C."""
import json, os, sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V3, eval_b as EB
import ecm as E, ecm_rmap as ER, eval_core as EC, eval_virtual as EV, decisions as DC

sel = json.load(open(os.path.join(V3.OUT, "selected_r2.json")))["none"]["cfg"]
which = sys.argv[1]
key = "dis" if which.startswith("bottom") else "chg"
ci = [f"{a}_{b}" for a, b in V3.BV.TYPES].index(which)
path = os.path.join(V3.BV.OUT, "tune", f"tune_{which}_p0.npz")
pk = EC.load_pack(path); dd = np.load(path[:-4] + "_dec.npz"); Cref = float(np.mean(pk["Q"]))
res = {}
for bname, bank in (("old", E.ModelBank()), ("map", ER.ModelBankRMap())):
    rows = []
    for s in range(3):
        seed = int(np.random.SeedSequence([V3.TUNE_BASES[s], ci, 0]).generate_state(1)[0])
        EV.SPAN = 24 * 3600.0
        t0 = float(EV.start_times(pk, 1, seed)[0]); w = EV.window(pk, t0); a = int(np.searchsorted(pk["t"], t0))
        R = len(EV.RUNS); Cn = bank.Qnom
        vseed = int(np.random.SeedSequence([V3.TUNE_BASES[s], ci, 0, 7]).generate_state(1)[0])
        ia, ii, Vm, Ba = EB.measured(w, Cn, seed, EB.offset_path(w["t"] - w["t"][0], "const", Cn, vseed))
        z0, Q0 = EC.initial_errors(w, R, seed + 1)
        f = EC.make_filter(w, bank, "accurate", R, z0, Q0, tune=sel)
        cut, top = EC.event_flags(w); t = w["t"]
        sop_at = {int(i) - a: j for j, i in enumerate(dd["sop_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
        se = 0.0; n = 0
        for kk in range(len(t)):
            dt = t[kk] - t[kk - 1] if kk else 0.0
            f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
            if kk % 60 == 0 and t[kk] >= t[0] + EV.EXCL:
                se += np.mean((f.soc()[0] - w["z"][:, kk]) ** 2); n += 1
            if kk in sop_at:
                j = sop_at[kk]
                tru = dd["sop_dis" if key == "dis" else "sop_chg"][j]; cap = 5.0 if key == "dis" else 2.0
                if tru >= cap * Cref * (1 - 1e-9):
                    continue
                st = DC.state(f); m = 0 if key == "dis" else 1
                est = DC.sop(st, Cref)[m][0]
                st2 = dict(st); st2["z"] = np.broadcast_to(w["z"][:, kk], st["z"].shape).copy()
                est2 = DC.sop(st2, Cref)[m][0]
                rows.append((tru / Cref, est / Cref, est2 / Cref))
        rows.append(("soc", np.sqrt(se / n) * 100))
    a = np.array([r for r in rows if r[0] != "soc"], float)
    socs = [r[1] for r in rows if r[0] == "soc"]
    print(f"{which} {bname}: n={len(a)} truth mean {a[:, 0].mean():.2f} C | |est-tru| {np.mean(abs(a[:, 1] - a[:, 0])) * 100:.0f} % C | "
          f"with true SOC {np.mean(abs(a[:, 2] - a[:, 0])) * 100:.0f} % C (bias {np.mean(a[:, 2] - a[:, 0]) * 100:+.0f}) | "
          f"level-0 SOC RMSE run 0 per start {np.round(socs, 2)}", flush=True)
