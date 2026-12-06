import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L, pybamm
pv, win = L.base_values(); x0, x100, y100, y0 = win
xs = np.linspace(0, 1, 5001)
Unf = pv["Negative electrode OCP [V]"]
Un = np.array([float(np.ravel(Unf(pybamm.Scalar(v)).evaluate())[0]) for v in xs])
grid, Vd, Vc, Id, Ic, _, _ = L.c30_branches("P25")
m = (grid >= 0.05) & (grid <= 0.95)
def bad(a, b):
    x = a + grid * (b - a); u = np.interp(x, xs, Un)
    s = 0.0
    for V in (Vd, Vc):
        up = V + u; d = np.diff(up[m]); s += np.sum(np.clip(-d, 0, None))
    return s
print("Prada window", round(x0,4), round(x100,4), "non-monotone total drop [mV]", round(bad(x0, x100)*1000, 1))
best = min(((bad(a, b), a, b) for a in np.arange(0, 0.451, 0.005) for b in np.arange(0.45, 1.0001, 0.005) if 0.65 <= b - a <= 0.9), key=lambda r: r[0])
top = sorted(((bad(a, b), a, b) for a in np.arange(0, 0.451, 0.005) for b in np.arange(0.45, 1.0001, 0.005) if 0.65 <= b - a <= 0.9))[:5]; print("top5", [(round(r[1],3), round(r[2],3), round(r[0]*1000,1)) for r in top])
print("best window", round(best[1],4), round(best[2],4), "drop", round(best[0]*1000,1), "mV")
np.save(r"D:\VirtualBMS\results\lfp_cell\un_table.npy", np.c_[xs, Un])