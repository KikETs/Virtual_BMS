"""POST HOC (after supplement 35): separate the cause of the larger level-0 SOC RMSE of 'none' in re-test 2.
2 x 2: pack set {re-test 1 test packs + re-test 1 seeds, re-test 2 test packs + re-test 2 seeds}
     x estimator cell model {old constant-R0 ModelBank, new R0-map ModelBankRMap}.
Method 'none' with its setting (identical in both re-tests), variant const, all error levels, SOC RMSE only
(no decisions). The diagonal cells must reproduce the registered rows of eval_v3 / eval_v4 exactly.
Output: results\\eval_v4\\posthoc\\cross.jsonl
"""
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V3
import eval_v4 as V4

OUT = os.path.join(V4.OUT, "posthoc", "cross.jsonl")
CFG = dict(sig_iproc=0.02, sig_v=0.01, sig_vt=0.3)
SETS = {"v3": (V3.packs("test"), V3.TEST_BASES), "v4": (V4.packs("test"), V4.TEST_BASES)}


def work(job):
    pset, model, j = job
    import ecm as E
    import ecm_rmap as ER
    if not hasattr(ER, "_orig_bank"):
        ER._orig_bank = ER.ModelBankRMap
    ER.ModelBankRMap = ER._orig_bank if model == "new" else E.ModelBank
    a = time.time()
    try:
        r = V4.run(j, decisions=False, long=False)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-600:], job=str(job[:2]) + str(j[:5]))
    r.update(pset=pset, model=model, sec=time.time() - a)
    return r


if __name__ == "__main__":
    jobs = []
    for pset, (pk, bases) in SETS.items():
        for model in ("old", "new"):
            jobs += [(pset, model, (p, ci, k, s, "const", "none", CFG, bases)) for (p, ci, k, en, pa) in pk for s in range(3)]
    done = set()
    if os.path.exists(OUT):
        done = {(r["pset"], r["model"], r["pack"], r["set"]) for r in map(json.loads, open(OUT)) if "error" not in r}
    jobs = [j for j in jobs if (j[0], j[1], os.path.basename(j[2][0]), j[2][3]) not in done]
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    print(f"cross: {len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "22")), maxtasksperchild=20) as pool, open(OUT, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 60 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)
