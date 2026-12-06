import numpy as np, json
for f in ("deep4", "mid4"):
    d = np.load(rf"D:\VirtualBMS\results\packs_test\{f}.npz", allow_pickle=False)
    ev = json.loads(str(d["events"])); meta = json.loads(str(d["meta"]))
    z, V, I, ph = d["z"], d["V"], d["I"], d["phase"]
    kinds = {}
    for e in ev: kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f, "| events", kinds, "| SOC range per cell", [(round(float(a.min()), 3), round(float(a.max()), 3)) for a in z], "| V range", round(float(V.min()), 3), round(float(V.max()), 3))
    print("   phases", {p: int((ph == p).sum()) for p in np.unique(ph)}, "| I C-rate range", round(float(I.min() / d["Q"].mean()), 2), round(float(I.max() / d["Q"].mean()), 2), "| final SOC spread", round(float(z[:, -1].max() - z[:, -1].min()), 4), "| meta q", np.round(meta["q"], 4))