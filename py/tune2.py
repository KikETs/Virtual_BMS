"""Re-tuning after the covariance-collapse finding (supplement 13). Tuning packs only; same windows, seeds, runs and
objective as tune.py (supplement 12). Changes: grid extended with the SOC process noise (current, in C) and wider
sig_v; sig_vt fixed at 0.3 V (0.05 V lost for every method and setting in the first tuning); the three
capacity-measurement methods also get the end-point SOC SD floor z_floor. Mean-difference: the difference process
noise follows the mean process noise at the registered ratio (0.005 / 0.02 = 1/4).
Output: D:\\VirtualBMS\\results\\tuning2\\raw.jsonl and selected.json.
"""
import glob
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune as T

OUT = r"D:\VirtualBMS\results\tuning2"
METHODS = T.METHODS
COMMON = {"proposed", "abl_common"}
CAPMEAS = {"proposed", "abl_events", "tang"}
GRID = dict(sig_v=[0.01, 0.02, 0.05, 0.1], sig_iproc=[0.02, 0.2, 0.5], sig_vt=[0.3])
GRID_COMMON = dict(p0_g=[0.005, 0.02])
GRID_CAP = dict(z_floor=[0.0, 0.02, 0.05])


def configs(method):
    g = dict(GRID)
    if method in COMMON:
        g.update(GRID_COMMON)
    if method in CAPMEAS:
        g.update(GRID_CAP)
    keys = list(g)
    out = [dict(zip(keys, v)) for v in itertools.product(*(g[k] for k in keys))]
    if method == "meandiff":
        for c in out:
            c["sig_iproc_d"] = c["sig_iproc"] / 4
    return out


def summarize():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "raw.jsonl"))]
    sel = {}
    for m in METHODS:
        best = None
        for ci, cfg in enumerate(configs(m)):
            rr = [r for r in rows if r["method"] == m and r["ci"] == ci]
            if not rr:
                continue
            s = np.median(np.concatenate([r["soc_rmse"] for r in rr]))
            q = np.median(np.concatenate([r["q_err"] for r in rr]))
            print(f"{m:13s} {ci:2d} {cfg}  n {len(rr):3d}  SOC {s:6.2f}  Q {q:6.2f}  objective {s + q:6.2f}")
            if best is None or s + q < best[0] - 1e-12:
                best = (s + q, ci, cfg, s, q, len(rr))
        if best:
            sel[m] = dict(ci=best[1], cfg=best[2], soc=best[3], q=best[4], n=best[5])
    json.dump(sel, open(os.path.join(OUT, "selected.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize(); sys.exit()
    P = T.packs()
    done = set()
    raw = os.path.join(OUT, "raw.jsonl")
    if os.path.exists(raw):
        for l in open(raw):
            r = json.loads(l); done.add((r["method"], r["ci"], r["pack"]))
    jobs = [(m, ci, cfg, pi, p) for m in METHODS for ci, cfg in enumerate(configs(m)) for pi, p in enumerate(P)
            if (m, ci, os.path.basename(p)) not in done]
    jobs.sort(key=lambda j: -int(os.path.basename(j[4]).split("_n")[1].split("_")[0]))   # big packs first
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "6")), maxtasksperchild=20) as pool, open(raw, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(T.work, jobs), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 100 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    summarize()
