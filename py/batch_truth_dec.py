"""Run truth_dec.main on many packs in parallel (supplement 25/26). Skips packs whose _dec.npz exists.
Usage: python batch_truth_dec.py <glob>   (NWORK env, default 16)
"""
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def one(p):
    import truth_dec as T
    a = time.time()
    try:
        T.main(p)
        d = np.load(p[:-4] + "_dec.npz")
        return p, time.time() - a, float(np.max(d["resim_max_dv"])), None
    except Exception:
        import traceback
        return p, time.time() - a, None, traceback.format_exc()[-600:]


if __name__ == "__main__":
    packs = sorted(p for p in glob.glob(sys.argv[1]) if not p.endswith("_dec.npz") and not os.path.exists(p[:-4] + "_dec.npz"))
    print(f"{len(packs)} packs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "16")), maxtasksperchild=1) as pool:
        for i, (p, sec, dv, err) in enumerate(pool.imap_unordered(one, packs), 1):
            if err:
                print(f"[{i}/{len(packs)}] ERROR {os.path.basename(p)}\n{err}", flush=True)
            else:
                print(f"[{i}/{len(packs)}] {time.time() - t0:7.0f}s {sec:6.0f}s max dV {dv * 1000:.4f} mV {os.path.basename(p)}", flush=True)
