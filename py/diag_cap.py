"""Diagnosis on tuning packs only: does the capacity estimate learn within a 24 h window?
Logs events in the window, capacity measurements accepted, and |Q/Qtrue-1| at start / end per method."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecm as E, eval_core as EC, eval_virtual as EV, estimators as ES

sel = json.load(open(r"D:\VirtualBMS\results\tuning\selected.json"))
bank = E.ModelBank()
P = sorted(glob.glob(r"D:\VirtualBMS\results\packs\tune\*.npz"))
pick = [int(a) for a in sys.argv[1:]] or [0, 7, 20, 33, 46, 53]
orig = ES.JointEKF._capacity_measurement
LOG = []
def logged(self, runs=None):
    if self.last_evt is not None:
        z1 = self.last_evt[0]; dzs = z1 - self.x[:, :self.N]
        ok = np.abs(dzs) >= self.tn["dz_min"]
        if runs is not None: ok &= runs[:, None]
        LOG.append(int(ok.sum()))
    return orig(self, runs)
ES.JointEKF._capacity_measurement = logged

for pi in pick:
    path = P[pi]; pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([20261203, pi]).generate_state(1)[0])
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    cut, top = EC.event_flags(w)
    R = len(EV.RUNS)
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    q0 = np.mean(np.abs(Q0 / w["Q"][None] - 1)) * 100
    print(f"{os.path.basename(path)}  t0 {t0/3600:.1f} h  cut {int(cut.sum())}  top {int(top.sum())}  Q0err {q0:.2f}")
    for m in ["accurate", "proposed", "abl_events", "tang"]:
        LOG.clear()
        r = EV.run_window(pk, bank, m, t0, seed, tune=sel[m]["cfg"])
        print(f"   {m:11s} SOC {np.median(r['soc_rmse']):5.2f}  Qend {np.median(r['q_err']):5.2f}  "
              f"capmeas calls {len(LOG)} accepted cells {sum(LOG)}")
