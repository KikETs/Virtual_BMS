"""Tuning packs only. At every accepted capacity measurement: Qm/Qtrue-1 (actual error), claimed relative SD,
SOC errors at both end points, split into anchored cell vs other cells."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecm as E, eval_core as EC, eval_virtual as EV, estimators as ES

sel = json.load(open(r"D:\VirtualBMS\results\tuning\selected.json"))
bank = E.ModelBank()
P = sorted(glob.glob(r"D:\VirtualBMS\results\packs\tune\*.npz"))
STATE = {}
orig = ES.JointEKF._capacity_measurement
REC = []
def logged(self, runs=None):
    zt = STATE["zt"]; Qt = STATE["Qt"]
    if self.last_evt is not None:
        z1, v1, q1 = self.last_evt
        z = self.x[:, :self.N]; var = self.zvar(); q = self.qcount
        dzs = z1 - z
        ok = np.abs(dzs) >= self.tn["dz_min"]
        if runs is not None: ok &= runs[:, None]
        Qm = (q - q1) / np.where(ok, dzs, 1)
        sd = np.sqrt((v1 + var) / np.maximum(dzs ** 2, 1e-6))
        e1 = z1 - STATE["zt1"][None]; e2 = z - zt[None]
        for r, j in zip(*np.nonzero(ok)):
            REC.append(dict(err=Qm[r, j] / Qt[j] - 1, sd=sd[r, j], e1=e1[r, j], e2=e2[r, j], s1=np.sqrt(v1[r, j]),
                            s2=np.sqrt(var[r, j]), anchored=bool(STATE["anch"][r, j])))
    out = orig(self, runs)
    if runs is None:
        STATE["zt1"] = zt.copy()
    return out
ES.JointEKF._capacity_measurement = logged

def run(pi, m):
    pk = EC.load_pack(P[pi])
    seed = int(np.random.SeedSequence([20261203, pi]).generate_state(1)[0])
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0); N = w["V"].shape[0]; R = len(EV.RUNS)
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, bank.Qnom, seed)
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, m, R, z0, Q0, tune=sel[m]["cfg"])
    cut, top = EC.event_flags(w)
    STATE["Qt"] = w["Q"]; STATE["zt1"] = w["z"][:, 0].copy()
    t = w["t"]
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        STATE["zt"] = w["z"][:, k]
        STATE["anch"] = np.zeros((R, N), bool)
        if cut[k] or top[k]:
            j = np.argmin(Vm[:, :, k], 1) if cut[k] else np.argmax(Vm[:, :, k], 1)
            STATE["anch"][np.arange(R), j] = True
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))

for m in ["proposed", "abl_events"]:
    REC.clear()
    for pi in [0, 20, 33]:
        run(pi, m)
    a = np.array([r["anchored"] for r in REC])
    for name, msk in (("anchored", a), ("other", ~a)):
        if msk.sum() == 0: continue
        err = np.array([r["err"] for r in REC])[msk]; sd = np.array([r["sd"] for r in REC])[msk]
        e1 = np.array([r["e1"] for r in REC])[msk]; e2 = np.array([r["e2"] for r in REC])[msk]
        s1 = np.array([r["s1"] for r in REC])[msk]; s2 = np.array([r["s2"] for r in REC])[msk]
        print(f"{m:11s} {name:8s} n {msk.sum():4d}  Qm err mean {err.mean()*100:6.2f}% |err| med {np.median(np.abs(err))*100:5.2f}%"
              f"  claimed SD med {np.median(sd)*100:5.2f}%  | SOC err start rms {np.sqrt(np.mean(e1**2))*100:5.2f} (claimed {np.median(s1)*100:4.2f})"
              f"  end rms {np.sqrt(np.mean(e2**2))*100:5.2f} (claimed {np.median(s2)*100:4.2f})")
