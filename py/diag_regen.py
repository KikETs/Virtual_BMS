"""Scan finished pack files for voltage excursions beyond the pack limits and false discharge-cutoff events."""
import glob
import json
import os

import numpy as np

rows = []
for f in sorted(glob.glob(r"D:\VirtualBMS\results\packs\*\*.npz")):
    d = np.load(f, allow_pickle=False)
    V, ph, t = d["V"], d["phase"], d["t"]
    ev = json.loads(str(d["events"]))
    vmax = V.max(0)
    drive = ph == "drive"
    over = int((vmax > 3.605).sum())
    over_drive = int((vmax[drive] > 3.605).sum())
    false_cut = 0
    for e in ev:
        if e["kind"] == "discharge_cutoff":
            k = min(np.searchsorted(t, e["t"]), len(t) - 1)
            if V[:, max(k - 1, 0):k + 1].min() > 2.51:
                false_cut += 1
    rows.append((os.path.basename(f), over, over_drive, float(vmax.max()), float(V.min()), false_cut))

bad = [r for r in rows if r[1] or r[5]]
print(f"files {len(rows)}; with V>3.605 anywhere {sum(1 for r in rows if r[1])}; in drive {sum(1 for r in rows if r[2])}; "
      f"with false discharge-cutoff events {sum(1 for r in rows if r[5])}")
print(f"overall max V {max(r[3] for r in rows):.3f}; min V {min(r[4] for r in rows):.3f}")
for r in bad[:15]:
    print(r)
