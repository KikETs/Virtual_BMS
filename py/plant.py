"""Virtual pack plant: series LFP cells, each a copy of the confirmed LFP virtual cell (refit 2) with its own
capacity, resistance and initial SOC. Sign convention: current > 0 is discharge.

Two ways to run a cell:
- Cell.run(t, I): whole current profile in one solve (fast), used when the pack current is known in advance.
- Cell.step(dt, I): stepping with a constant current over dt, used inside closed loops (charger CV, cut-offs).
"""
import json
import os
import sys

import numpy as np
import pybamm

os.environ.setdefault("LFP_REFIT", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lfp_cell as L  # noqa: E402

L.QSCALE_ON = True
THETA = json.load(open(r"D:\VirtualBMS\results\plant\lfp_theta_refit2.json"))["theta"]


class Cell:
    def __init__(self, soc0=0.5, h0=-1.0, qscale=1.0, rscale=1.0, T_c=25.0, theta=None):
        th = dict(THETA if theta is None else theta)
        th["Rc"] = th["Rc"] * rscale + 0.0
        self.th, self.soc0, self.h0, self.qscale, self.T_c = th, soc0, h0, qscale, T_c
        self.rscale = rscale
        self.Q = L.Q_TARGET * qscale
        self._sim = None

    def values(self):
        pv = L.make_values(self.th, self.soc0, self.h0, self.T_c, self.qscale)
        if self.rscale != 1.0:   # resistance spread: scale the exchange currents down and add series resistance
            for dom in ("Negative", "Positive"):
                f0 = pv[f"{dom} electrode exchange-current density [A.m-2]"]
                pv[f"{dom} electrode exchange-current density [A.m-2]"] = (lambda f, s: (lambda ce, cs, cmax, T: f(ce, cs, cmax, T) / s))(f0, self.rscale)
        return pv

    def run(self, t, I):
        model = pybamm.lithium_ion.SPMe(L.MODEL_OPTIONS)
        pv = self.values()
        pv["Current function [A]"] = pybamm.Interpolant(t - t[0], I, pybamm.t, interpolator="linear")
        sim = pybamm.Simulation(model, parameter_values=pv, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
        sol = sim.solve(t_eval=t - t[0], t_interp=t - t[0])
        out = {k: np.full(len(t), np.nan) for k in ("V", "z")}
        n = len(sol["Voltage [V]"].entries)
        out["V"][:n] = sol["Voltage [V]"].entries
        out["z"][:n] = self.soc0 - sol["Discharge capacity [A.h]"].entries / self.Q
        return out

    def _build_stepper(self):
        model = pybamm.lithium_ion.SPMe(L.MODEL_OPTIONS)
        pv = self.values()
        pv["Current function [A]"] = "[input]"
        self._sim = pybamm.Simulation(model, parameter_values=pv, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
        self._sol = None

    def step(self, dt, I, npts=2):
        if self._sim is None:
            self._build_stepper()
        self._sol = self._sim.step(dt, npts=npts, inputs={"Current function [A]": float(I)}, starting_solution=self._sol, save=False)
        V = float(self._sol["Voltage [V]"].entries[-1])
        z = self.soc0 - float(self._sol["Discharge capacity [A.h]"].entries[-1]) / self.Q
        return V, z


if __name__ == "__main__":
    import time
    c = Cell(soc0=0.8)
    t = np.arange(0, 3600.0, 1.0)
    I = 2.5 * np.sin(t / 60.0) + 1.0
    t0 = time.time(); r = c.run(t, I); a = time.time() - t0
    c2 = Cell(soc0=0.8)
    t0 = time.time()
    for k in range(600):
        V, z = c2.step(1.0, I[k])
    b = time.time() - t0
    t0 = time.time()
    for k in range(60):
        V, z = c2.step(60.0, 1.0)
    cst = time.time() - t0
    print(f"run 1 h at 1 s: {a:.2f} s (V end {r['V'][-1]:.3f}, z end {r['z'][-1]:.3f}); step x600 at 1 s: {b:.2f} s; step x60 at 60 s: {cst:.2f} s")
