"""Real-data check 2 (supplement 44, reported only, no verdict): real_mm.py (supplement 43) with the new method
'shared_cpn' added. Data, models, grids, runs, starts, truth and summary as real_mm / real_eval; settings: level M2 of
results\\eval_mm2\\selected_r2.json (for indep / common / shared these equal supplement 43's settings).
The patches below run at import, so the spawned worker processes (which re-import this module) use them too.
Usage: python real_mm2.py run | summary   -> results\\eval_real_mm2\\rows.jsonl, summary.md
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as ES
import eval_mm2 as M2
import real_eval as RE
import real_mm as RM

RM.OUT = r"D:\VirtualBMS\results\eval_real_mm2"
RM.SEL = os.path.join(M2.OUT, "selected_r2.json")
RM.METHODS = ["indep", "common", "shared", "shared_cpn"]
RM.NAMES = dict(RM.NAMES, shared_cpn="공통 전류 잡음을 둔 공통 오차 구조 공동 추정")


def make_filter(bank, method, R, z0, Q0):
    N, Cn = len(bank.params), bank.Qnom
    tune = RM.cfg(method)
    f = M2.make_class()(bank.params, ES.TablesN(bank.ocv0, bank.M), Cn, Cn, R, z0, np.zeros((R, N)), Q0,
                        common=method != "indep", events=False, capupd=False, tune=tune)
    f.sig_ic = tune.get("sig_ic", 0.0) if method == "shared_cpn" else 0.0
    if method in ("shared", "shared_cpn"):
        idx = np.arange(N)
        f.P[:, :N, :N] = tune["p0_zc"] ** 2
        f.P[:, idx, idx] = tune["p0_zc"] ** 2 + RM.P0_ZI ** 2
    return f


RM.make_filter = make_filter


def work(job):
    return RM.work(job)


if __name__ == "__main__":
    os.makedirs(RM.OUT, exist_ok=True)
    if sys.argv[1] == "summary":
        RM.summary(); sys.exit()
    out = os.path.join(RM.OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["ds"], r["mode"], r.get("test"), r.get("set"), r.get("start"), r["method"]))
    jobs = [("A", "essl2", m) for m in RM.METHODS if ("essl2", "A", None, None, None, m) not in done]
    jobs += [("B", d, tid, key, i0, s, j, m) for (d, tid, key, i0, s, j) in RE.b_starts("elerix") for m in RM.METHODS
             if (d, "B", tid, s, j, m) not in done]
    print(f"real check 2: {len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "10")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 30 == 0 or i == len(jobs) or r["mode"] == "A":
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr} last {r['ds']} {r['method']} {r['sec']:.0f}s", flush=True)
