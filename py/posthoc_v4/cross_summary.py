"""Summary of cross.jsonl: (1) reproduction of registered rows on the diagonal, (2) pack-median SOC RMSE per level
for each (pack set, model, pack type), (3) per-pack level-0 values for ends none x park zero."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V3
import eval_v4 as V4

rows = [r for r in map(json.loads, open(os.path.join(V4.OUT, "posthoc", "cross.jsonl"))) if "error" not in r]
types = [f"{a}_{b}" for a, b in V4.BV.TYPES]
# (1) reproduction
for pset, model, d in (("v3", "old", V3.OUT), ("v4", "new", V4.OUT)):
    reg = {(r["pack"], r["set"]): r["soc_rmse"] for r in map(json.loads, open(os.path.join(d, "test.jsonl")))
           if "error" not in r and r["method"] == "none" and r["variant"] == "const"}
    mine = [r for r in rows if r["pset"] == pset and r["model"] == model]
    diff = [np.max(np.abs(np.array(r["soc_rmse"]) - np.array(reg[(r["pack"], r["set"])]))) for r in mine]
    print(f"reproduce {pset}/{model}: {len(mine)} rows, max |diff| {max(diff) if diff else float('nan'):.2e}")
# (2) pack medians per level
acc = defaultdict(lambda: defaultdict(list))
for r in rows:
    acc[(r["pset"], r["model"], r["ci"])][r["k"]].append(np.asarray(r["soc_rmse"]).reshape(5, 2).mean(1))
print("pack-median SOC RMSE per level 0-4 (%)")
for ci, ty in enumerate(types):
    for pset in ("v3", "v4"):
        for model in ("old", "new"):
            d = acc.get((pset, model, ci))
            if d:
                pv = np.array([np.mean(v, 0) for v in d.values()])
                print(f"{ty:12s} packs {pset} model {model}: {np.round(np.median(pv, 0), 2)}")
# (3) per-pack level 0, ends none x park zero
ci = types.index("none_zero")
for pset in ("v3", "v4"):
    for model in ("old", "new"):
        d = acc.get((pset, model, ci), {})
        print(f"none_zero {pset} {model} level-0 per pack:", [round(float(np.mean(d[k], 0)[0]), 1) for k in sorted(d)])
