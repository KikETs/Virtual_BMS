"""Tuning on the virtual tuning packs only (registered step 3; protocol in supplement 12).

Every method gets the same grid; common-state methods also get the initial gain SD. One evaluation window per tuning
pack (start seed base 20261203), all ten current-error runs, identical sensor noise and initial errors across methods
and settings (common random numbers). Objective = median SOC RMSE (%) + median end-of-window capacity error (%),
over all packs and runs. Output: D:\\VirtualBMS\\results\\tuning\\raw.jsonl and selected.json.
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
OUT = r"D:\VirtualBMS\results\tuning"
METHODS = ["accurate", "common_model", "meandiff", "tang", "proposed", "abl_common", "abl_events", "accurate_zero"]
COMMON = {"proposed", "abl_common"}
GRID = dict(sig_v=[0.005, 0.01, 0.02], sig_vt=[0.05, 0.3])
GRID_COMMON = dict(p0_g=[0.005, 0.02])


def configs(method):
    g = dict(GRID, **(GRID_COMMON if method in COMMON else {}))
    keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*(g[k] for k in keys))]


def packs():
    return sorted(glob.glob(r"D:\VirtualBMS\results\packs\tune\*.npz"))


def work(job):
    method, ci, cfg, pi, path = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([20261203, pi]).generate_state(1)[0])
    t0 = float(EV.start_times(pk, 1, seed)[0])
    a = time.time()
    r = EV.run_window(pk, bank, method, t0, seed, tune=cfg)
    return dict(method=method, ci=ci, cfg=cfg, pack=os.path.basename(path), t0=t0, sec=time.time() - a,
                soc_rmse=r["soc_rmse"].tolist(), q_err=r["q_err"].tolist())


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
    P = packs()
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
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    summarize()
