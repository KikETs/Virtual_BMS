"""Development check before registration (tuning packs of re-test 1 only; no test pack is opened):
improvements of the shared SOC-error structure after supplement 42 (level-0 harm came from the common current
offset/gain states absorbing per-cell model error).

Idea: a series pack's cells share one current measurement, so a current error moves every cell's SOC together.
Model this coupling in the covariance instead of (or besides) estimating an explicit offset:
  shared_nob  shared initial SOC structure, offset/gain states frozen (p0_b = p0_g = rw_b = rw_g = 0)
  shared_cpn  shared_nob + correlated process noise from the shared current:
              Q_zz += (sig_ic * Cn * dt / 3600)^2 u u',  u_j = 1 / Q_j  (the diagonal sig_iproc stays as the
              per-cell part)
  shared_cpn_b  shared_cpn with the offset/gain states kept (p0_g 0.005)
Same packs, starts (const and rw), mismatch seeds, window, errors as eval_mm tuning; the baselines indep / common /
shared are read from results\\eval_mm\\tune_raw.jsonl (identical jobs).
Output results\\dev_improve\\rows.jsonl. Usage: python dev_improve.py [n_jobs]
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_mm as MM

OUT = r"D:\VirtualBMS\results\dev_improve"
METHODS = ["shared_nob", "shared_cpn", "shared_cpn_b"]
FROZEN = dict(p0_b=0.0, p0_g=0.0, rw_b=0.0, rw_g=0.0)


def grid(method):
    out = []
    for v, i in itertools.product((0.01, 0.05, 0.2), (0.02, 0.2)):
        base = dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_zc=0.05)
        if method == "shared_nob":
            out.append(dict(base, **FROZEN))
        else:
            for c in (0.2, 0.5, 1.0, 2.0):
                out.append(dict(base, sig_ic=c, **(FROZEN if method == "shared_cpn" else dict(p0_g=0.005))))
    return out


def make_class():
    import estimators as ES

    class CorrEKF(ES.JointEKF):
        sig_ic = 0.0

        def step(self, dt, ia, ii, B, Vm, flags=None):
            if dt > 0 and self.sig_ic > 0:
                N = self.N
                u = self.Cn * dt / (3600.0 * self.Q)                     # (R, N)
                self.P[:, :N, :N] += self.sig_ic ** 2 * u[:, :, None] * u[:, None, :]
            super().step(dt, ia, ii, B, Vm, flags)
    return CorrEKF


def run(job):
    path, ci, k, s, variant, level, method, tune = job
    import ecm as E
    import estimators as ES
    import eval_core as EC
    import eval_virtual as EV
    import eval_b as EB
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    bases = MM.TUNE_BASES
    seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    R = len(EV.RUNS); N = w["V"].shape[0]; Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
    ia, ii, Vm, Ba = EB.measured(w, Cn, seed, EB.offset_path(w["t"] - w["t"][0], variant, Cn, vseed))
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    meta = pk["meta"]
    acc = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])]
    prm, ocvN = MM.mismatch(acc, bank.ocv0, N, level, int(np.random.SeedSequence([MM.MSEED_TUNE, ci, k]).generate_state(1)[0]))
    tab = ES.TablesN(ocvN, np.repeat(np.asarray(bank.M)[None, :], N, 0))
    f = make_class()(prm, tab, Cn, Cn, R, z0, np.zeros((R, N)), Q0, common=True, events=False, capupd=False, tune=tune)
    f.sig_ic = tune.get("sig_ic", 0.0)
    idx = np.arange(N)
    f.P[:, :N, :N] = tune["p0_zc"] ** 2
    f.P[:, idx, idx] = tune["p0_zc"] ** 2 + MM.P0_ZI ** 2
    t = w["t"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(R); n = 0
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=False, top=False))
        while g < len(tg) and t[kk] >= tg[g]:
            se += np.mean((f.soc() - w["z"][None, :, kk]) ** 2, axis=1); n += 1; g += 1
    return dict(pack=os.path.basename(path), ci=ci, k=k, set=s, variant=variant, level=level, method=method, cfg=tune,
                soc_rmse=(np.sqrt(se / n) * 100).tolist())


def work(job):
    a = time.time()
    try:
        r = run(job); r["sec"] = time.time() - a; return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-800:], job=str(job[:7]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(p, ci, k, s, v, lv, m, c) for (p, ci, k, en, pa) in MM.packs("tune") for s in range(3) for v in MM.VARIANTS
            for lv in MM.LEVELS_M for m in METHODS for c in grid(m)]
    out = os.path.join(OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["pack"], r["set"], r["variant"], r["level"], r["method"], json.dumps(r["cfg"], sort_keys=True)))
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[3], j[4], j[5], j[6], json.dumps(j[7], sort_keys=True)) not in done]
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "10")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)
