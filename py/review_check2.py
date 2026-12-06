import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L, pybamm
ev = lambda f, v: float(np.ravel(f(pybamm.Scalar(v)).evaluate())[0])
pv, win = L.base_values(); x0, x100, y100, y0 = win
lith, delith = L.branch_ocps(pv, win)
grid, Vd, Vc, Id, Ic, _, _ = L.c30_branches("P25")
x = x0 + grid * (x100 - x0); y = y0 + grid * (y100 - y0)
Un = np.array([ev(pv["Negative electrode OCP [V]"], v) for v in x])
Vd_imp = np.array([ev(lith, v) for v in y]) - Un - Id * L.R_C30
Vc_imp = np.array([ev(delith, v) for v in y]) - Un + Ic * L.R_C30
mid = (grid >= .1) & (grid <= .9)
for nm, a, b in (("discharge", Vd_imp, Vd), ("charge", Vc_imp, Vc)):
    d = (a - b) * 1000
    print(f"{nm}: implied minus measured, mid RMS {np.sqrt(np.mean(d[mid]**2)):.2f} mV max {np.abs(d[mid]).max():.2f}; end RMS {np.sqrt(np.mean(d[~mid]**2)):.2f} mV")
ys = np.linspace(0.001, 0.999, 2000)
UL = np.array([ev(lith, v) for v in ys]); UD = np.array([ev(delith, v) for v in ys])
print("increasing steps lith/delith:", int((np.diff(UL) > 1e-9).sum()), int((np.diff(UD) > 1e-9).sum()), "| half-gap at y(z=0.5):", round((ev(delith, y0+0.5*(y100-y0)) - ev(lith, y0+0.5*(y100-y0)))/2*1000, 1), "mV")
print('eps_n', round(pv['Negative electrode active material volume fraction'],4), 'windows', [round(v,4) for v in win])
