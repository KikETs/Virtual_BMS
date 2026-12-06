import sys, numpy as np, scipy.io as sio, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L, pybamm
m = sio.loadmat(L.DATA + r"\A002_OCV_P25.mat", squeeze_me=True, struct_as_record=False)["OCVData"]
for n in ("script1", "script3"):
    s = getattr(m, n); st = s.step
    print(n, "steps:", [(int(k), int((st == k).sum()), round(float(np.median(s.current[st == k])), 4)) for k in np.unique(st)])
    ah = s.disAh if n == "script1" else s.chgAh
    k = (s.current < -0.05) if n == "script1" else (s.current > 0.05)
    print("   masked rows", int(k.sum()), "Ah monotonic", bool(np.all(np.diff(ah[k]) >= -1e-9)), "Ah span", round(float(ah[k][-1] - ah[k][0]), 4), "V range", round(float(s.voltage[k].min()), 3), round(float(s.voltage[k].max()), 3))
pv, win = L.base_values(); print("windows x0,x100,y100,y0", np.round(win, 4), "height", pv["Electrode height [m]"])
lith, delith = L.branch_ocps(pv, win)
ys = np.linspace(0.001, 0.999, 2000)
UL = np.array([float(np.ravel(lith(pybamm.Scalar(v)).evaluate())[0]) for v in ys]); UD = np.array([float(np.ravel(delith(pybamm.Scalar(v)).evaluate())[0]) for v in ys])
print("max jump lith/delith [mV]:", round(float(np.abs(np.diff(UL)).max() * 1000), 2), round(float(np.abs(np.diff(UD)).max() * 1000), 2))
inwin = (ys > win[2]) & (ys < win[3]); print("delith - lith inside window [mV]: min", round(float((UD - UL)[inwin].min() * 1000), 1), "median", round(float(np.median((UD - UL)[inwin]) * 1000), 1))
print("lith monotone decreasing in y (fraction of steps)", round(float(np.mean(np.diff(UL) <= 1e-6)), 3))
for nm, U in (("lith", UL), ("delith", UD)):
    d = np.abs(np.diff(U)); i = np.argsort(d)[-4:]
    print(nm, "largest steps at y:", [(round(float(ys[j]), 4), round(float(d[j] * 1000), 1)) for j in i], "| window y100,y0 =", round(win[2], 4), round(win[3], 4))
    inc = np.diff(U) > 1e-6
    print("   increasing steps inside window:", int((inc & inwin[1:]).sum()), "of", int(inwin.sum()), "max increase mV", round(float(np.diff(U)[inwin[1:]].max() * 1000), 2))
