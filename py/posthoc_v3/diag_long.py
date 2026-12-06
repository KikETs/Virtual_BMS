"""Post-hoc diagnosis of the late SOC error growth of common-state estimation in the 72 h windows (ends 'none').
For one pack / parking type, method 'common' with several settings, level 2 (runs 4, 5), const offset:
per 3 h: SOC RMSE, estimated offset b (% C), gain g (%), capacity error (%), R0 scale, true min/max SOC, phase share.
Usage: python diag_long.py <park zero|idle> <pack k> [cfg names...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V, eval_b as EB
import ecm as E, eval_core as EC, eval_virtual as EV

park = sys.argv[1]; k = int(sys.argv[2])
CFG = {"sel": dict(sig_v=0.1, sig_iproc=1, sig_vt=0.3, p0_g=0.08),
       "r0": dict(sig_v=0.1, sig_iproc=0.5, sig_vt=0.3, p0_g=0.02),
       "b": dict(sig_v=0.05, sig_iproc=0.2, sig_vt=0.3, p0_g=0.005)}
names = sys.argv[3:] or list(CFG)
which = f"none_{park}"
ci = [f"{a}_{b}" for a, b in V.BV.TYPES].index(which)
path = os.path.join(V.BV.OUT, "test", f"test_{which}_p{k}.npz")
bank = E.ModelBank(); pk = EC.load_pack(path)
s = 0; bases = V.TEST_BASES
seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
EV.SPAN = V.LONG_SPAN; t0 = float(pk["t"][0]); w = EV.window(pk, t0)
R = len(EV.RUNS); Cn = bank.Qnom
vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
var_path = EB.offset_path(w["t"] - w["t"][0], "const", Cn, vseed)
ia, ii, Vm, Ba = EB.measured(w, Cn, seed, var_path)
z0, Q0 = EC.initial_errors(w, R, seed + 1)
cut, top = EC.event_flags(w); t = w["t"]; Qt = np.asarray(pk["Q"], float)
BIN = 3 * 3600.0
for name in names:
    f = EC.make_filter(w, bank, "abl_common", R, z0, Q0, tune=CFG[name])
    acc = {}
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
        if kk % 30 == 0 and t[kk] >= t[0] + EV.EXCL:
            b = int((t[kk] - t[0]) // BIN)
            st = f.state()
            e = f.soc()[4:6] - w["z"][None, :, kk]
            a = acc.setdefault(b, dict(se=[], b=[], g=[], q=[], rs=[], zmin=[], zmax=[], rest=[]))
            a["se"].append(np.mean(e ** 2)); a["b"].append(st["b"][4:6] / Cn * 100); a["g"].append(st["g"][4:6] * 100)
            a["q"].append(np.mean(np.abs(st["Q"][4:6] / Qt[None] - 1)) * 100); a["rs"].append(np.mean(st["rs"][4:6]))
            a["zmin"].append(w["z"][:, kk].min()); a["zmax"].append(w["z"][:, kk].max())
            a["rest"].append(str(w["phase"][kk]) in ("rest", "idle"))
    print(f"== {which} p{k} cfg {name} {CFG[name]}  (true level 2: offset +0.5 / -0.5 % C, gain +0.5 %)")
    for b in sorted(acc):
        a = acc[b]; bb = np.mean(a["b"], 0); gg = np.mean(a["g"], 0)
        print(f"{b * 3:3d}-{b * 3 + 3:2d} h  rmse {np.sqrt(np.mean(a['se'])) * 100:5.2f}  b(+/-) {bb[0]:+.2f} {bb[1]:+.2f}  "
              f"g {gg[0]:+.2f} {gg[1]:+.2f}  |Q err| {np.mean(a['q']):4.1f}%  rs {np.mean(a['rs']):.2f}  "
              f"z {np.min(a['zmin']):.2f}-{np.max(a['zmax']):.2f}  park {np.mean(a['rest']) * 100:3.0f}%", flush=True)
