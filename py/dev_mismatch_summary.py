"""Summary of dev_mismatch rows: per mismatch level and method, the grid setting with the lowest median SOC RMSE over
all packs, starts and current-error runs (oracle choice on the same tuning packs, development only); then median SOC
RMSE at current-error levels 0 and 2 by end-visit type, ratio to indep, and capacity error."""
import json
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(r"D:\VirtualBMS\results\dev_mismatch\rows.jsonl")]
ENDS = {0: "none", 1: "none", 2: "top", 3: "top", 4: "bottom", 5: "bottom"}
LV = {0: [0, 1], 2: [4, 5], 4: [8, 9]}
by = defaultdict(list)
for r in rows:
    by[(r["level"], r["method"], json.dumps(r["cfg"], sort_keys=True))].append(r)
best = {}
for (lv, m, c), rr in by.items():
    v = np.median([x for r in rr for x in r["soc_rmse"]])
    if (lv, m) not in best or v < best[(lv, m)][0]:
        best[(lv, m)] = (v, c, rr)
for lv in ("M0", "M1", "M2"):
    print(f"== {lv}")
    ref = best.get((lv, "indep"))
    for m in ("indep", "zero", "common", "events", "coupled", "common_corr05", "common_corr10", "common_corr", "coupled_corr", "events_reopen",
              "coupled_reopen"):
        if (lv, m) not in best:
            continue
        v, c, rr = best[(lv, m)]
        line = f"{m:8s} {json.loads(c)['sig_v']:<5} {json.loads(c)['sig_iproc']:<5}"
        for e in ("none", "top", "bottom"):
            for l in (0, 2):
                x = np.median([r["soc_rmse"][i] for r in rr if ENDS[r["ci"]] == e for i in LV[l]])
                xr = np.median([r["soc_rmse"][i] for r in ref[2] if ENDS[r["ci"]] == e for i in LV[l]])
                line += f" | {e[:3]} L{l} {x:5.2f} ({x / xr:4.2f})"
        q = np.median([x for r in rr for x in r["q_err"]])
        line += f" | Q {q:4.2f}"
        print(line)
