import numpy as np
d = np.load(r"D:\VirtualBMS\results\lfp_cell\check_curves.npz")
g = d["grid"]
for nm, s, m in (("discharge", d["Vsd"], d["Vd"]), ("charge", d["Vsc"], d["Vc"])):
    e = (s - m) * 1000
    for lo, hi in ((0, .03), (.03, .1), (.9, .97), (.97, 1.0001)):
        k = (g >= lo) & (g < hi)
        print(f"{nm} SOC {lo:.2f}-{hi:.2f}: RMS {np.sqrt(np.mean(e[k]**2)):6.1f} mV, mean {e[k].mean():6.1f}, max|e| {np.abs(e[k]).max():6.1f}")
k = g <= 0.12
print("charge start z, meas V, sim V:", [(round(float(z),3), round(float(a),3), round(float(b),3)) for z, a, b in zip(g[k][::6], d["Vc"][k][::6], d["Vsc"][k][::6])])