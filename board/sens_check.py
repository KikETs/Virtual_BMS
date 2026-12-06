"""Sensitivity of the Python float64 reference itself: perturb the measured instantaneous current by +1e-6 A (far below
float32 rounding of the inputs) and rerun; if the SOC trace moves as much as the float32 port differs, the difference
is a property of the model (sign switch between the discharge and charge R0 tables at ~0 A), not a port error."""
import sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\board")
import gen_vectors as G
import ecm as E, ecm_rmap as ER, json

pk, w, sl, ia, ii, Vm, z0, Q0 = G.window()
for m, bank in (("cr", E.ModelBank()), ("rm", ER.ModelBankRMap())):
    sel = json.load(open(G.SEL[m]))
    for tr in ("common", "common_zero", "none"):
        _, a = G.run_ref(w, sl, bank, tr, sel[tr]["cfg"], ia.copy(), ii.copy(), Vm, z0, Q0)
        for eps in (1e-6, -1e-6):
            _, b = G.run_ref(w, sl, bank, tr, sel[tr]["cfg"], ia.copy(), ii.copy() + eps, Vm, z0, Q0)
            d = np.abs(a["z"] - b["z"]).max(1) * 100
            print(f"{m} {tr:12s} ii {eps:+.0e} A: trace max|d| {d.max():.4f} % at step {int(d.argmax())}, after step 600 {d[600:].max():.4f} %")
