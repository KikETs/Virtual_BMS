"""Smoke test of the estimators on one tuning pack: runs, timing, rough errors (development only, tuning set)."""
import sys
import time

import numpy as np

import ecm as E
import eval_core as EC

path = sys.argv[1]
methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["accurate", "common_model", "proposed", "abl_common", "abl_events"]
hours = float(sys.argv[3]) if len(sys.argv) > 3 else 24.0
pk = EC.load_pack(path)
k = np.searchsorted(pk["t"], hours * 3600)
for key in ("t", "I", "phase"):
    pk[key] = pk[key][:k]
for key in ("B", "V", "z"):
    pk[key] = pk[key][:, :k]
bank = E.ModelBank()
runs = [(0, 1), (2, 1), (2, -1), (4, 1)]
print(path, "N", pk["V"].shape[0], "samples", k, "events", sum(1 for e in pk["events"] if e["t"] <= pk["t"][-1]))
for m in methods:
    t0 = time.time()
    out = EC.run_joint(pk, bank, m, runs, seed=1)
    el = time.time() - t0
    err = out["z"] - out["z_true"][None]
    sc = out["t"] >= 600
    rmse = np.sqrt(np.mean(err[:, :, sc] ** 2, axis=(1, 2))) * 100
    qerr = np.abs(out["Q"][:, :, -1] / out["Q_true"][None] - 1).mean(1) * 100
    extra = ""
    if "b" in out["state"]:
        extra = f" b/Cn {np.round(out['state']['b'] / bank.Qnom * 100, 3)} g% {np.round(out['state']['g'] * 100, 3)}"
    print(f"{m:13s} {el:6.0f}s  SOC RMSE % per run {np.round(rmse, 2)}  |Q err| % {np.round(qerr, 2)}{extra}", flush=True)
