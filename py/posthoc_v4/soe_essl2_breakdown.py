"""POST HOC (after supplement 37 results): ESSL2 SOE signed error at the discharge start (t_rel < 0.1 h) and in the
middle (0.9-1.1 h) by life thirds, level 0 and 2, per setting and treatment; plus the true SOH range per third."""
import json
import numpy as np

rows = [json.loads(l) for l in open(r"D:\VirtualBMS\results\eval_real_soe\rows.jsonl")]
for st in ("t3", "r1", "r2"):
    for t in ("none", "zero", "common", "common_zero", "cm_none"):
        r = [x for x in rows if x["ds"] == "essl2" and x["setting"] == st and x["treat"] == t][0]
        ev = r["evals"]; en = r["enom"]
        cyc = np.array([e["seg"] for e in ev]); q = np.quantile(cyc, [1 / 3, 2 / 3]); tr = np.array([e["t_rel"] for e in ev]) / 3600
        s = (np.array([e["est"] for e in ev]) - np.array([e["truth"] for e in ev])[:, None]) / en * 100
        s = s.reshape(len(ev), 5, 2).mean(2)
        parts = [cyc <= q[0], (cyc > q[0]) & (cyc <= q[1]), cyc > q[1]]
        out = []
        for lo, hi in ((0, 0.1), (0.9, 1.1)):
            m = (tr >= lo) & (tr < hi)
            out.append(" ".join(f"{np.median(s[p & m, 0]):+.1f}/{np.median(s[p & m, 2]):+.1f}" for p in parts))
        print(f"{st} {t:12s} start {out[0]} | 1 h {out[1]}")
soh = np.array([e["soh"] for e in ev]); print("SOH per third", [f"{soh[p].min():.3f}-{soh[p].max():.3f}" for p in parts])
