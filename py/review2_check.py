import sys, numpy as np, scipy.io as sio, warnings, os; warnings.filterwarnings("ignore")
os.environ["LFP_REFIT"] = "3"
sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L, pybamm
m50 = sio.loadmat(os.path.join(L.DATA, "A002_DYN_50_P25.mat"), squeeze_me=True, struct_as_record=False)["DYNData"]
for nm, s, cut in (("s2", m50.script2, lambda v: v <= 2.001), ("s3", m50.script3, lambda v: v >= 3.599)):
    t, i, v = np.asarray(s.time, float), np.asarray(s.current, float), np.asarray(s.voltage, float)
    e = int(np.argmax(cut(v))) + 1
    print(nm, "points", len(t), "CC part", e, "Ah in part", round(float(np.sum(np.diff(t[:e]) * i[1:e]) / 3600), 4), "end V", round(v[e-1], 3))
for y0 in (0.70, 0.85, 0.99):
    L.Y0 = y0
    pv, win = L.base_values()
    lith, delith = L.branch_ocps(pv, win)
    ys = np.linspace(0.001, 0.999, 600)
    ev = lambda f, v: float(np.ravel(f(pybamm.Scalar(v)).evaluate())[0])
    UL = np.array([ev(lith, v) for v in ys])
    print(f"y0={y0}: window y100..y0 = {win[2]:.4f}..{win[3]:.4f}, lith monotone {bool(np.all(np.diff(UL) <= 1e-12))}, U at y0 {ev(lith, win[3]):.3f} V, at 0.999 {ev(lith, 0.999):.3f} V")
for nm in ("P15", "P35"):
    c = L.c30_cv(nm); print(nm, "Q", round(c["Q"], 4), "Id", round(c["Id"], 4), "zd_end", round(c["zd_end"], 4), "Rd", round(c["Rd"], 4))