import numpy as np
d = np.load(r"D:\VirtualBMS\results\lfp_cell\refit2\check_curves.npz"); g = d["grid"]
def cross(V, lvl):
    k = np.where(np.isfinite(V) & (V <= lvl))[0]
    return round(float(g[k].max()), 4) if len(k) else None
for lvl in (2.0, 2.5, 2.8, 3.0, 3.1):
    print(f"discharge reaches {lvl} V at SOC: measured {cross(d['Vd'], lvl)}, model {cross(d['Vsd'], lvl)}")
for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.9, 1.0001)):
    k = (g >= lo) & (g < hi) & np.isfinite(d["Vsd"]) & np.isfinite(d["Vd"])
    e = (d["Vsd"][k] - d["Vd"][k]) * 1000
    print(f"discharge SOC {lo}-{hi}: RMS {np.sqrt(np.mean(e**2)):.1f} mV mean {e.mean():.1f}")