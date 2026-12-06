"""Virtual test-pack evaluation (supplements 12 and 15). Settings from results\\tuning3\\selected_r2.json.
(B) random starts: per pack, 3 starts, one from each start seed set (bases 20261202, 20261204, 20261205),
    seed = SeedSequence([base, condition index, pack index]); 10 min + 24 h window; 10 error runs; all 8 methods.
(A) life runs: per pack, from t = 0 to the end of the pack, same initial-error rule (seed base 20261202), 8 methods.
Usage: python eval_test.py B|A [split]   (split 'tune' only for smoke checks; default 'test')
Output: D:\\VirtualBMS\\results\\eval_virtual\\{B,A}[_tune].jsonl (resumable).
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs as BP

OUT = r"D:\VirtualBMS\results\eval_virtual"
SEL = r"D:\VirtualBMS\results\tuning3\selected_r2.json"
METHODS = ["accurate", "common_model", "meandiff", "tang", "proposed", "abl_common", "abl_events", "accurate_zero"]
BASES = [20261202, 20261204, 20261205]


def pack_list(split):
    conds = list(itertools.product(BP.CELLS, BP.SPREADS, BP.BALS, BP.LOADS))
    npk = 10 if split == "test" else 1
    out = []
    for ci, (n, sp, bal, ld) in enumerate(conds):
        for k in range(npk):
            out.append((os.path.join(BP.OUT, split, f"{split}_n{n}_{sp}_{bal}_{ld}_p{k}.npz"), ci, k,
                        dict(n=n, spread=sp, bal=bal, load=ld)))
    return out


def work(job):
    mode, path, ci, k, cond, s = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    sel = json.load(open(SEL))
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    rows = []
    if mode == "B":
        seed = int(np.random.SeedSequence([BASES[s], ci, k]).generate_state(1)[0])
        EV.SPAN = 24 * 3600.0
        t0 = float(EV.start_times(pk, 1, seed)[0])
    else:
        seed = int(np.random.SeedSequence([BASES[0], ci, k, 1]).generate_state(1)[0])
        t0 = float(pk["t"][0])
        EV.SPAN = float(pk["t"][-1] - pk["t"][0])          # whole pack
    for m in METHODS:
        a = time.time()
        r = EV.run_window(pk, bank, m, t0, seed, tune=sel[m]["cfg"])
        rows.append(dict(mode=mode, pack=os.path.basename(path), ci=ci, k=k, cond=cond, set=s, t0=t0, method=m,
                         sec=time.time() - a, soc_rmse=r["soc_rmse"].tolist(), q_err=r["q_err"].tolist(),
                         cell_rmse=np.round(r["cell_rmse"], 4).tolist()))
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "test"
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{mode}{'' if split == 'test' else '_' + split}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["pack"], r["set"]))
    sets = range(3) if mode == "B" else range(1)
    jobs = [(mode, p, ci, k, cond, s) for (p, ci, k, cond) in pack_list(split) for s in sets
            if (os.path.basename(p), s) not in done]
    jobs.sort(key=lambda j: -j[4]["n"])
    print(f"{mode} {split}: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "24")), maxtasksperchild=10) as pool, open(out, "a") as fo:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
