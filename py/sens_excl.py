"""Convergence-exclusion sensitivity (section 4; definition in supplement 17). Reported only, verdict stays at 10 min.
Same packs, starts, seeds, settings and filter runs as eval_test.py (B); the window stays 10 min + 24 h and only the
start of scoring changes: 0, 10 and 30 min after t0 (10 s grid, time weighted). The 10 min value must equal
eval_test.py B (checked on each job against B.jsonl when available).
Usage: python sens_excl.py [split]   -> results\\eval_virtual\\sens_excl[_tune].jsonl (resumable)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as ET

EXCLS = [0.0, 600.0, 1800.0]


def score(pk, bank, method, t0, seed, tune):
    import eval_core as EC
    import eval_virtual as EV
    EV.SPAN = 24 * 3600.0
    w = EV.window(pk, t0)
    N = w["V"].shape[0]
    R = len(EV.RUNS)
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, bank.Qnom, seed)
    base = method
    if method == "accurate_zero":
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
        base = "accurate"
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, base, R, z0, Q0, tune=tune)
    cut, top = EC.event_flags(w)
    t = w["t"]
    tg = np.arange(t[0], t[-1], 10.0)            # contains t[0] + 600 and t[0] + 1800 exactly
    zs = np.empty((R, N, len(tg))); zt = np.empty((N, len(tg)))
    g = 0
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        while g < len(tg) and t[k] >= tg[g]:
            zs[:, :, g] = f.soc(); zt[:, g] = w["z"][:, k]; g += 1
    err = zs[:, :, :g] - zt[None, :, :g]
    tg = tg[:g]
    out = {}
    for ex in EXCLS:
        m = tg >= t[0] + ex - 1e-9
        out[str(int(ex // 60))] =(np.sqrt(np.mean(err[:, :, m] ** 2, axis=(1, 2))) * 100).tolist()
    return out


def work(job):
    path, ci, k, cond, s, split = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    sel = json.load(open(ET.SEL))
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([ET.BASES[s], ci, k]).generate_state(1)[0])
    t0 = float(EV.start_times(pk, 1, seed)[0])
    rows = []
    for m in ET.METHODS:
        r = score(pk, bank, m, t0, seed, sel[m]["cfg"])
        rows.append(dict(pack=os.path.basename(path), ci=ci, k=k, cond=cond, set=s, t0=t0, method=m, soc_rmse=r))
    return rows


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    out = os.path.join(ET.OUT, f"sens_excl{'' if split == 'test' else '_' + split}.jsonl")
    ref = {}
    bfile = os.path.join(ET.OUT, f"B{'' if split == 'test' else '_' + split}.jsonl")
    if os.path.exists(bfile):
        for l in open(bfile):
            r = json.loads(l); ref[(r["pack"], r["set"], r["method"])] = np.array(r["soc_rmse"])
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["pack"], r["set"]))
    jobs = [(p, ci, k, cond, s, split) for (p, ci, k, cond) in ET.pack_list(split) for s in range(3)
            if (os.path.basename(p), s) not in done]
    if len(sys.argv) > 2:                         # optional job limit for checks
        jobs = jobs[:int(sys.argv[2])]
    jobs.sort(key=lambda j: -j[3]["n"])
    print(f"sens {split}: {len(jobs)} jobs", flush=True)
    t0 = time.time(); worst = 0.0
    with Pool(int(os.environ.get("NWORK", "24")), maxtasksperchild=10) as pool, open(out, "a") as fo:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                key = (r["pack"], r["set"], r["method"])
                if key in ref:
                    worst = max(worst, float(np.max(np.abs(np.array(r["soc_rmse"]["10"]) - ref[key]))))
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s  max |10 min - B| {worst:.2e}", flush=True)
