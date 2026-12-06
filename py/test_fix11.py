"""Re-run one batch job with the fixed simulator and check the pack limits (supplement 11 check)."""
import collections
import sys
import time

import numpy as np

import batch_packs as B
import run_pack as R

name = sys.argv[1]
job = [j for j in B.jobs() if j[0].endswith(name)][0]
_, n, sp, bal, ld, seed, split = job
t0 = time.time()
res = R.run(n, sp, bal, ld, seed, split)
V, ph, z = res["V"], res["phase"], res["z"]
vmax = V.max(0)
print(f"{name}: {time.time() - t0:.0f} s, {res['t'][-1] / 3600:.1f} h, samples {len(res['t'])}")
for p in np.unique(ph):
    m = ph == p
    print(f"  {p:15s} Vmax {vmax[m].max():.4f}  Vmin {V[:, m].min():.4f}")
print("  z range", float(z.min()), float(z.max()))
print("  events", dict(collections.Counter(e["kind"] for e in res["events"])))
for e in res["events"]:
    if e["kind"] == "discharge_cutoff":
        k = min(np.searchsorted(res["t"], e["t"]), len(res["t"]) - 1)
        if V[:, max(k - 1, 0):k + 1].min() > 2.51:
            print("  FALSE CUTOFF at", e["t"])
