"""Development check before registration (tuning packs of re-test 1 only; no test pack is opened):
does the coupling information (end events, shared-charge capacity measurements, common current states) help when the
estimator's per-cell models are WRONG, as on the real data?

Per-cell model mismatch (fixed per pack and mismatch seed, applied to the filter's model only):
  OCV offset  d_j ~ N(0, s_ocv)            added to the shared OCV table (cell j's table = ocv0 + d_j)
  resistance  R0d, R0c, R1, R2 x exp(s_r * N(0, 1))   one factor per cell
Levels: M0 (0, 0), M1 (3 mV, 0.2), M2 (6 mV, 0.3).
Methods (JointEKF on the mismatched per-cell models): indep, zero (rest zeroing), common, events (events + capacity
measurement), coupled (common + events + capacity measurement). Small grid per method: sig_v x sig_iproc.
Output results/dev_mismatch/rows.jsonl: SOC RMSE per run (all cells), capacity error at the window end (mean |Q/Qtrue-1|).
Usage: python dev_mismatch.py [n_jobs]"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_v3 as BV

OUT = r"D:\VirtualBMS\results\dev_mismatch"
LEVELS_M = {"M0": (0.0, 0.0), "M1": (0.003, 0.2), "M2": (0.006, 0.3)}
METHODS = {"indep": (False, False, False, False), "zero": (False, False, False, True),
           "common": (True, False, False, False), "events": (False, True, True, False),
           "coupled": (True, True, True, False),
           # second dev round: correlated initial SOC covariance (shared part 0.15, individual 0.03, as the registered
           # initial error U[10, 20] % common + N(0, 3 %) individual), so that information on one cell reaches all cells
           "common_corr": (True, False, False, False), "coupled_corr": (True, True, True, False),
           # third dev round: at each end event, re-open the SOC covariance with the shared structure before the
           # pseudo-measurement (the filter is overconfident at events), so the event corrects every cell
           "coupled_reopen": (True, True, True, False), "events_reopen": (True, True, False, False)}
METHODS.update({"common_corr05": (True, False, False, False), "common_corr10": (True, False, False, False)})
CORR = {"common_corr", "coupled_corr", "coupled_reopen", "events_reopen", "common_corr05", "common_corr10"}
SC0 = {"common_corr05": 0.05, "common_corr10": 0.10}   # fourth dev round: shared initial SD other than 0.15
REOPEN = {"coupled_reopen", "events_reopen"}
SC_RE, SI_RE = 0.05, 0.02          # shared and individual SD added at an event
GRID = [dict(sig_v=v, sig_iproc=i, sig_vt=0.3) for v in (0.01, 0.05, 0.2) for i in (0.02, 0.2)]
BASES = [20261223, 20261226, 20261227]          # re-test 1 tuning start seeds
MSEED = 20261240


def mismatch(params, ocv0, N, level, seed):
    s_ocv, s_r = LEVELS_M[level]
    rng = np.random.default_rng(seed)
    d = s_ocv * rng.standard_normal(N)
    f = np.exp(s_r * rng.standard_normal(N))
    out = []
    for p, fj in zip(params, f):
        q = dict(p)
        for k in ("R0d", "R0c", "R1", "R2"):
            q[k] = p[k] * fj
        out.append(q)
    return out, np.asarray(ocv0)[None, :] + d[:, None]


def run(job):
    path, ci, k, s, level, method, tune = job
    import ecm as E
    import estimators as ES
    import eval_core as EC
    import eval_virtual as EV
    import eval_b as EB
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([BASES[s], ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    R = len(EV.RUNS); N = w["V"].shape[0]; Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([BASES[s], ci, k, 7]).generate_state(1)[0])
    ia, ii, Vm, Ba = EB.measured(w, Cn, seed, EB.offset_path(w["t"] - w["t"][0], "const", Cn, vseed))
    common, events, capupd, zero = METHODS[method]
    if zero:
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    meta = pk["meta"]
    acc = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])]
    mseed = int(np.random.SeedSequence([MSEED, ci, k]).generate_state(1)[0])
    prm, ocvN = mismatch(acc, bank.ocv0, N, level, mseed)
    tab = ES.TablesN(ocvN, np.repeat(np.asarray(bank.M)[None, :], N, 0))
    f = ES.JointEKF(prm, tab, Cn, Cn, R, z0, np.zeros((R, N)), Q0, common=common, events=events, capupd=capupd,
                    tune=dict(tune, p0_g=0.005, z_floor=0.05))
    if method in CORR:
        idx = np.arange(N)
        sc = SC0.get(method, 0.15)
        f.P[:, :N, :N] = sc ** 2
        f.P[:, idx, idx] = sc ** 2 + 0.03 ** 2
    if method in REOPEN:
        orig = f._pseudo

        def pseudo(j, zval, sig, f=f, orig=orig, N=N):
            ix = np.arange(N)
            f.P[:, :N, :N] += SC_RE ** 2
            f.P[:, ix, ix] += SI_RE ** 2
            orig(j, zval, sig)
        f._pseudo = pseudo
    cut, top = EC.event_flags(w)
    t = w["t"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(R); n = 0
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
        while g < len(tg) and t[kk] >= tg[g]:
            se += np.mean((f.soc() - w["z"][None, :, kk]) ** 2, axis=1); n += 1; g += 1
    qerr = np.mean(np.abs(f.Q / pk["Q"][None, :] - 1), axis=1) * 100
    return dict(pack=os.path.basename(path), ci=ci, set=s, level=level, method=method, cfg=tune,
                soc_rmse=(np.sqrt(se / n) * 100).tolist(), q_err=qerr.tolist(), ncut=int(cut.sum()), ntop=int(top.sum()))


def work(job):
    a = time.time()
    try:
        r = run(job); r["sec"] = time.time() - a; return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-800:], job=str(job[:6]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pk = [(os.path.join(BV.OUT, "tune", f"tune_{en}_{pa}_p0.npz"), ci, 0) for ci, (en, pa) in enumerate(BV.TYPES)]
    jobs = [(p, ci, k, s, lv, m, c) for (p, ci, k) in pk for s in range(3) for lv in LEVELS_M for m in METHODS for c in GRID]
    out = os.path.join(OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["pack"], r["set"], r["level"], r["method"], json.dumps(r["cfg"], sort_keys=True)))
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[3], j[4], j[5], json.dumps(j[6], sort_keys=True)) not in done]
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "22")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 100 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)
