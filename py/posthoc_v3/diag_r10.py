"""10 s discharge pulse (1 C and 3 C) from 1 h rest after a C/3 discharge: plant voltage drop vs the estimator ECM
(nominal cell q = r = 1, ECM states at rest: v1 = v2 = 0, h = -1). Effective 10 s resistance = drop / I."""
import sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import plant as P, ecm as E
bank = E.ModelBank(); p = bank.params(1.0, 1.0); Q = bank.Qnom
print("ECM", {k: round(v, 4) for k, v in p.items()}, "Qnom", Q)
for z in (0.50, 0.20, 0.10, 0.06, 0.04, 0.03):
    out = []
    for c in (1.0, 3.0):
        cell = P.Cell(soc0=z, h0=-1.0)
        t = np.r_[0.0, np.arange(1.0, 11.0, 1.0)]
        I = np.r_[0.0, np.full(10, c * Q)]
        try:
            V = cell.run(t, I)
            V = V["V"]; V = V[np.isfinite(V)]
            dv_p = V[0] - V[-1]
        except Exception as e:
            dv_p = np.nan
        i = c * Q
        dv_e = p["R0d"] * i + p["R1"] * (1 - np.exp(-10 / p["tau1"])) * i + p["R2"] * (1 - np.exp(-10 / p["tau2"])) * i
        ocv_e = float(E.interp_table(bank.ocv0, z) - E.interp_table(bank.M, z))
        out.append(f"{c:.0f}C plant dV {dv_p * 1e3:6.1f} mV (V0 {V[0]:.3f}, V10 {V[-1]:.3f}) ECM dV {dv_e * 1e3:5.1f} mV (OCVdis {ocv_e:.3f})")
    print(f"z={z:.2f}  " + " | ".join(out), flush=True)
