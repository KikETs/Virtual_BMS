"""Implementation check: estimator started at the true SOC and capacity, no current error (development, tuning pack)."""
import sys

import numpy as np

import ecm as E
import eval_core as EC
import estimators as ES

path = sys.argv[1]
method = sys.argv[2]
hours = float(sys.argv[3])
pk = EC.load_pack(path)
k = np.searchsorted(pk["t"], hours * 3600)
for key in ("t", "I", "phase"):
    pk[key] = pk[key][:k]
for key in ("B", "V", "z"):
    pk[key] = pk[key][:, :k]
bank = E.ModelBank()
N = pk["V"].shape[0]
meta = pk["meta"]
params = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])] if method != "common_model" else [bank.params(1, 1)] * N
ia, ii, Vm, Ba = EC.measured(pk, [(0, 1)], bank.Qnom, 1)
common = method in ("proposed", "abl_common")
f = ES.JointEKF(params, ES.Tables(bank.ocv0, bank.M), bank.Qnom, bank.Qnom, 1, pk["z"][None, :, 0], -np.ones((1, N)),
                pk["Q"][None, :], common=common, tune=__import__("json").loads(__import__("os").environ.get("TUNE", "{}")))
t = pk["t"]
err, vres, ph = [], [], pk["phase"]
for j in range(len(t)):
    dt = t[j] - t[j - 1] if j else 0.0
    # open-loop prediction residual before the update, for the model check
    f.step(dt, ia[:, j], ii[:, j], Ba[:, j], Vm[:, :, j])
    err.append(f.x[0, :N] - pk["z"][:, j])
err = np.array(err)
for a, b in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 80)):
    m = (t >= a * 3600) & (t < b * 3600)
    if m.any():
        print(f"{a:3d}-{b:3d} h  SOC RMSE {np.sqrt(np.mean(err[m] ** 2)) * 100:.2f} %  max {np.abs(err[m]).max() * 100:.2f} %  phases {sorted(set(ph[m]))}")
print("Q est / true", np.round(f.Q[0] / pk["Q"], 3))
print("R0 scale", np.round(f.rs[0], 3))
if common:
    print("b/Cn %", f.x[0, 2 * N] / bank.Qnom * 100, "g %", f.x[0, 2 * N + 1] * 100)

