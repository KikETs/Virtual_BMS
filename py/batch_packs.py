"""Generate the virtual-pack truth data (supplement 10). Resumable: existing files are skipped.

Tuning set : 1 pack per condition, tuning drive pool, seeds from base 20261203.
Test set   : 10 packs per condition, test drive pool, seeds from base 20261202.
Conditions : cells {4, 12, 24} x spread {small, medium, large} x balancing {none, passive, active} x load {deep, mid}.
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

OUT = r"D:\VirtualBMS\results\packs"
CELLS, SPREADS, BALS, LOADS = (4, 12, 24), ("small", "medium", "large"), ("none", "passive", "active"), ("deep", "mid")


def jobs():
    conds = list(itertools.product(CELLS, SPREADS, BALS, LOADS))
    out = []
    for split, base, npk in (("tune", 20261203, 1), ("test", 20261202, 10)):
        for ci, (n, sp, bal, ld) in enumerate(conds):
            for k in range(npk):
                seed = int(np.random.SeedSequence([base, ci, k]).generate_state(1)[0])
                name = f"{split}_n{n}_{sp}_{bal}_{ld}_p{k}.npz"
                out.append((os.path.join(OUT, split, name), n, sp, bal, ld, seed, split))
    # tuning first, then test; within each, large packs first so the tail is short
    out.sort(key=lambda j: (j[6] != "tune", -j[1]))
    return out


def work(job):
    path, n, sp, bal, ld, seed, split = job
    if os.path.exists(path):
        return path, "skip", 0.0
    import run_pack as R
    t0 = time.time()
    try:
        res = R.run(n, sp, bal, ld, seed, split)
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
    for s in ("tune", "test"):
        os.makedirs(os.path.join(OUT, s), exist_ok=True)
    J = jobs()
    print(f"{len(J)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "18")), maxtasksperchild=4) as pool:
        for i, (p, st, sec) in enumerate(pool.imap_unordered(work, J), 1):
            print(f"[{i}/{len(J)}] {time.time() - t0:7.0f}s {st[:200]} {sec:6.0f}s {os.path.basename(p)}", flush=True)
    print("done", flush=True)
