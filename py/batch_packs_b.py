"""Part B virtual packs (supplement 25): 12 cells, medium spread, no balancing, load {deep, mid} x rest type
{daily, short, none}, 3 days. Tuning: 1 pack per type (seed base 20261211); test: 10 per type (base 20261210).
Output D:\\VirtualBMS\\results\\packs_b\\{tune,test}\\<split>_<load>_<rest>_p<k>.npz (resumable).
Usage: python batch_packs_b.py [tune|test|all]
"""
import itertools
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = r"D:\VirtualBMS\results\packs_b"
LOADS, RESTS = ("deep", "mid"), ("daily", "short", "none")
TYPES = list(itertools.product(LOADS, RESTS))


def jobs(which):
    out = []
    for split, base, npk in (("tune", 20261211, 1), ("test", 20261210, 10)):
        if which not in ("all", split):
            continue
        for ci, (ld, rt) in enumerate(TYPES):
            for k in range(npk):
                seed = int(np.random.SeedSequence([base, ci, k]).generate_state(1)[0])
                out.append((os.path.join(OUT, split, f"{split}_{ld}_{rt}_p{k}.npz"), ld, rt, seed, split))
    return out


def work(job):
    path, ld, rt, seed, split = job
    if os.path.exists(path):
        return path, "skip", 0.0
    import run_pack as R
    t0 = time.time()
    try:
        res = R.run(12, "medium", "none", ld, seed, split, rest_type=rt)
        ev = res.pop("events"); meta = res.pop("meta")
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, t=res["t"], I=res["I"].astype(np.float32), B=res["B"].astype(np.float32), V=res["V"].astype(np.float32),
                            z=res["z"].astype(np.float32), Q=res["Q"], phase=res["phase"].astype(str),
                            events=json.dumps(ev, default=float), meta=json.dumps(meta))
        os.replace(tmp, path)
        return path, "ok", time.time() - t0
    except Exception:
        return path, "ERR " + traceback.format_exc()[-400:], time.time() - t0


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in ("tune", "test"):
        os.makedirs(os.path.join(OUT, s), exist_ok=True)
    J = jobs(which)
    print(f"{len(J)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "20")), maxtasksperchild=2) as pool:
        for i, (p, st, sec) in enumerate(pool.imap_unordered(work, J), 1):
            print(f"[{i}/{len(J)}] {time.time() - t0:7.0f}s {st[:300]} {sec:6.0f}s {os.path.basename(p)}", flush=True)
    print("done", flush=True)
