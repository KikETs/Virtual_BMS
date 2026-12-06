"""Tuning packs only. Covariance calibration vs noise settings: SOC RMSE, end capacity error, and the ratio
actual SOC RMS error / median claimed SOC SD (1 = calibrated)."""
import glob, json, os, sys, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = sorted(glob.glob(r"D:\VirtualBMS\results\packs\tune\*.npz"))
PICK = [0, 7, 20, 33, 46, 53]
CFGS = [dict(sig_v=.01), dict(sig_v=.05), dict(sig_v=.1), dict(sig_v=.01, sig_iproc=.2),
        dict(sig_v=.05, sig_iproc=.2), dict(sig_v=.02, sig_iproc=.5), dict(sig_v=.05, sig_iproc=.5)]

def work(job):
    ci, m, pi = job
    import ecm as E, eval_core as EC, eval_virtual as EV
    bank = E.ModelBank()
    pk = EC.load_pack(P[pi])
    seed = int(np.random.SeedSequence([20261203, pi]).generate_state(1)[0])
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0); R = len(EV.RUNS)
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, bank.Qnom, seed)
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    cfg = dict(CFGS[ci], sig_vt=0.3)
    f = EC.make_filter(w, bank, m, R, z0, Q0, tune=cfg)
    cut, top = EC.event_flags(w)
    t = w["t"]; tg = np.arange(t[0] + EV.EXCL, t[-1], 60.0); g = 0
    E2, S2 = [], []
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        while g < len(tg) and t[k] >= tg[g]:
            E2.append(((f.soc() - w["z"][:, k][None]) ** 2).ravel()); S2.append(f.zvar().ravel()); g += 1
    E2, S2 = np.concatenate(E2), np.concatenate(S2)
    rm = np.sqrt(np.mean(E2)) * 100
    qe = np.median(np.mean(np.abs(f.Q / w["Q"][None] - 1), 1)) * 100
    return ci, m, pi, rm, qe, np.sqrt(np.mean(E2) / np.mean(S2))

if __name__ == "__main__":
    jobs = [(ci, m, pi) for ci in range(len(CFGS)) for m in ("accurate", "proposed") for pi in PICK]
    with Pool(6) as pool:
        res = pool.map(work, jobs)
    for ci, cfg in enumerate(CFGS):
        for m in ("accurate", "proposed"):
            rr = [r for r in res if r[0] == ci and r[1] == m]
            print(f"{str(cfg):35s} {m:9s} SOC {np.median([r[3] for r in rr]):5.2f}  Qend {np.median([r[4] for r in rr]):5.2f}"
                  f"  actual/claimed {np.median([r[5] for r in rr]):6.1f}")
