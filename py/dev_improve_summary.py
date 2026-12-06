"""Summary of the improvement development check (tuning packs only, oracle setting choice on the same packs).
Baselines indep / common / shared from results\\eval_mm\\tune_raw.jsonl (same jobs), candidates from
results\\dev_improve\\rows.jsonl. Per (mismatch level, method): the setting with the lowest median SOC RMSE over all
runs; then tuning-pack analogues of supplement 41's criteria (one pack per type, so condition value = median over
3 starts x 2 signs and ratio = ratio of these medians):
  A1  level 2, ends none/top x park x {const, rw} (8): share of ratio vs indep <= 0.8
  A2  level 0, 6 types (const): median ratio vs indep
  A3  level 2, the 8 conditions of A1: median ratio vs common
"""
import json
from collections import defaultdict

import numpy as np

ROWS = [json.loads(l) for l in open(r"D:\VirtualBMS\results\eval_mm\tune_raw.jsonl")]
ROWS += [json.loads(l) for l in open(r"D:\VirtualBMS\results\dev_improve\rows.jsonl")]
ENDS = {0: "none", 1: "none", 2: "top", 3: "top", 4: "bottom", 5: "bottom"}
METHODS = ["indep", "zero", "common", "shared", "shared_nob", "shared_cpn", "shared_cpn_b"]

by = defaultdict(list)
for r in ROWS:
    by[(r["level"], r["method"], json.dumps(r["cfg"], sort_keys=True))].append(r)
best = {}
for (lv, m, c), rr in by.items():
    v = np.median([x for r in rr for x in r["soc_rmse"]])
    if (lv, m) not in best or v < best[(lv, m)][0]:
        best[(lv, m)] = (v, c, rr)


def cond(rr, ci, var, el):
    return np.median([r["soc_rmse"][2 * el + s] for r in rr if r["ci"] == ci and r["variant"] == var for s in (0, 1)])


for lv in ("M0", "M1", "M2"):
    print(f"== {lv}")
    ind, com = best[(lv, "indep")][2], best[(lv, "common")][2]
    for m in METHODS:
        if (lv, m) not in best:
            continue
        v, c, rr = best[(lv, m)]
        cfg = json.loads(c)
        a1 = [cond(rr, ci, var, 2) / cond(ind, ci, var, 2) for ci in range(4) for var in ("const", "rw")]
        a2 = [cond(rr, ci, "const", 0) / cond(ind, ci, "const", 0) for ci in range(6)]
        a3 = [cond(rr, ci, var, 2) / cond(com, ci, var, 2) for ci in range(4) for var in ("const", "rw")]
        l0 = " ".join(f"{x:.2f}" for x in a2)
        print(f"{m:13s} all {v:5.2f} | A1 share {np.mean(np.array(a1) <= 0.8):.2f} (med {np.median(a1):.2f}) | "
              f"A2 med {np.median(a2):.2f} [{l0}] | A3 med {np.median(a3):.2f} | "
              f"sig_v {cfg['sig_v']} sig_iproc {cfg['sig_iproc']} sig_ic {cfg.get('sig_ic', '-')} p0_g {cfg.get('p0_g', '-')}")
