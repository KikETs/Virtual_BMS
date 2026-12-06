import sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\VirtualBMS\py")
import plant as P, pybamm, lfp_cell as L
c = P.Cell(soc0=0.8)
t = np.arange(0, 7200.0, 1.0); I = 1.5 + 1.0 * np.sin(t / 50.0)
full = c.run(t, I)
# phase A: first hour, phase B: second hour from A's final state
model = pybamm.lithium_ion.SPMe(L.MODEL_OPTIONS)
pv = c.values(); tA = t[:3601]
pv["Current function [A]"] = pybamm.Interpolant(tA, I[:3601], pybamm.t)
simA = pybamm.Simulation(model, parameter_values=pv, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
solA = simA.solve(t_eval=tA, t_interp=tA)
t0 = time.time()
modelB = simA.built_model if False else model.set_initial_conditions_from(solA, inplace=False)
pvB = c.values(); tB = t[3600:] - 3600
pvB["Current function [A]"] = pybamm.Interpolant(tB, I[3600:], pybamm.t)
simB = pybamm.Simulation(modelB, parameter_values=pvB, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
solB = simB.solve(t_eval=tB, t_interp=tB)
print("handoff build+solve", round(time.time() - t0, 2), "s")
VB = solB["Voltage [V]"].entries
n = len(VB); print("B length", n, "termination", solB.termination); print("V B first", VB[:3], "full", full["V"][3600:3603]); print("max |dV| over valid part [mV]:", round(float(np.max(np.abs(VB - full["V"][3600:3600+n]))) * 1000, 3)); print("V around stop B", VB[-3:], "full", full["V"][3600+n-3:3600+n])
print("hysteresis state end A, start B:", float(solA["X-averaged positive electrode hysteresis state"].entries[-1]), float(solB["X-averaged positive electrode hysteresis state"].entries[0]))
print('Dcap end A', float(solA['Discharge capacity [A.h]'].entries[-1]), 'Dcap start B', float(solB['Discharge capacity [A.h]'].entries[0]))
