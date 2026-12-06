import pandas as pd, numpy as np, glob, os
R = r"E:\driving_profiles\Field_CellToPack_LFP_ESS\_parquet"
for g in ("ESSL1", "ESSL2"):
    rows = []
    for f in sorted(glob.glob(os.path.join(R, g, "cells", "*.parquet"))):
        d = pd.read_parquet(f, columns=["meta_cycle", "meta_initial_capacity_Ah", "meta_DR", "meta_SOH"])
        first = d[d.meta_cycle == d.meta_cycle.min()].iloc[0]
        rows.append(dict(cell=os.path.basename(f)[:-8], q0=float(first.meta_initial_capacity_Ah), dr0=float(first.meta_DR), cyc0=int(first.meta_cycle)))
    T = pd.DataFrame(rows)
    print(g, "n", len(T), "initial capacity mean", round(T.q0.mean(), 3), "CV %", round(T.q0.std() / T.q0.mean() * 100, 2), "| DR first-cycle values (unit?)", T.dr0.round(4).tolist()[:8])