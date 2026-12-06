"""Edge extension of the tuning (supplement 14). Tuning packs only; windows, seeds, runs and objective as tune.py.
For each method, every tuned key whose selected value lies on the edge of the values tried so far is extended by two
further values beyond that edge (ladder below); keys at an interior value stay fixed at the selected value. Only new
settings are run. Selection = best objective over all settings tried for that method in tuning2 + all edge rounds
(tie: the one tried earlier). Repeat while a selected value is still on an edge, at most two rounds.
Usage: python tune3.py <round 1|2>   (round r reads the selection after round r-1)
Output: D:\\VirtualBMS\\results\\tuning3\\raw.jsonl, selected_r<r>.json
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune as T
import tune2 as T2

OUT = r"D:\VirtualBMS\results\tuning3"
LADDER = dict(sig_v=[0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6],
              sig_iproc=[0.02, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0],
              p0_g=[0.0003, 0.0006, 0.00125, 0.0025, 0.005, 0.02, 0.04, 0.08, 0.16, 0.32],
              z_floor=[0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
KEYS = ["sig_v", "sig_iproc", "p0_g", "z_floor"]


def key(cfg):
    return json.dumps({k: cfg[k] for k in sorted(cfg)})


def rows_all():
    rows = []
    for i, f in enumerate([os.path.join(T2.OUT, "raw.jsonl"), os.path.join(OUT, "raw.jsonl")]):
        if os.path.exists(f):
            for n, l in enumerate(open(f)):
                r = json.loads(l); r["order"] = (i, n); rows.append(r)
    return rows


def select(rows):
    by = {}
    for r in rows:
        by.setdefault((r["method"], key(r["cfg"])), []).append(r)
    sel = {}
    for m in T.METHODS:
        best = None
        for (mm, k), rr in by.items():
            if mm != m or len(rr) < len(T.packs()):
                continue
            s = np.median(np.concatenate([x["soc_rmse"] for x in rr]))
            q = np.median(np.concatenate([x["q_err"] for x in rr]))
            o = min(x["order"] for x in rr)
            if best is None or s + q < best[0] - 1e-12 or (abs(s + q - best[0]) <= 1e-12 and o < best[5]):
                best = (s + q, rr[0]["cfg"], s, q, len(rr), o)
        tried = {kk: sorted({x["cfg"][kk] for (mm, _), xs in by.items() if mm == m for x in xs[:1] if kk in x["cfg"]})
                 for kk in KEYS}
        sel[m] = dict(cfg=best[1], soc=best[2], q=best[3], n=best[4],
                      edge=[kk for kk in KEYS if kk in best[1] and len(tried[kk]) > 1 and
                            best[1][kk] in (tried[kk][0], tried[kk][-1])])
    return sel


def extension(m, s, rows):
    cfg = s["cfg"]
    done = {key(r["cfg"]) for r in rows if r["method"] == m}
    tried = {kk: sorted({r["cfg"][kk] for r in rows if r["method"] == m and kk in r["cfg"]}) for kk in KEYS}
    axes = {}
    for kk in KEYS:
        if kk not in cfg:
            continue
        if kk in s["edge"]:
            lad = LADDER[kk]; i = lad.index(cfg[kk])
            new = lad[i + 1:i + 3] if cfg[kk] == tried[kk][-1] else lad[max(0, i - 2):i]
            axes[kk] = sorted(set([cfg[kk]] + new))
        else:
            axes[kk] = [cfg[kk]]
    ks = list(axes)
    out = []
    for v in itertools.product(*(axes[k] for k in ks)):
        c = dict(cfg); c.update(dict(zip(ks, v)))
        if m == "meandiff":
            c["sig_iproc_d"] = c["sig_iproc"] / 4
        if key(c) not in done:
            out.append(c)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rnd = int(sys.argv[1])
    rows = rows_all()
    prev = select([r for r in rows if r.get("round", 0) < rnd])
    P = T.packs()
    jobs = []
    for m in T.METHODS:
        for c in extension(m, prev[m], rows):
            for pi, p in enumerate(P):
                jobs.append((m, -1, c, pi, p))
    jobs.sort(key=lambda j: -int(os.path.basename(j[4]).split("_n")[1].split("_")[0]))
    print(f"round {rnd}: {len(jobs)} jobs; edges before: { {m: prev[m]['edge'] for m in prev} }", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "6")), maxtasksperchild=20) as pool, open(os.path.join(OUT, "raw.jsonl"), "a") as fo:
        for i, r in enumerate(pool.imap_unordered(T.work, jobs), 1):
            r["round"] = rnd
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 100 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    sel = select(rows_all())
    json.dump(sel, open(os.path.join(OUT, f"selected_r{rnd}.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))
