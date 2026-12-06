"""Measured C/30 OCV branches of the UCCS A123 26650 cell (Plett OCV protocol): script1 = C/30 discharge at T, script3 = C/30 charge at T."""
import scipy.io as sio, numpy as np, json, os
D = r"E:\driving_profiles\UCCS_A123_26650_LFP\OCVdata"
OUT = r"D:\VirtualBMS\results\lfp_cell"
grid = np.linspace(0, 1, 201)
res = {}
for T in ["N25", "N15", "N05", "P05", "P15", "P25", "P35", "P45"]:
    m = sio.loadmat(os.path.join(D, f"A002_OCV_{T}.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    s1, s3 = m.script1, m.script3
    # discharge branch: only the constant C/30 discharge step (current < -0.05 A)
    k = s1.current < -0.05; ah = s1.disAh[k] - s1.disAh[k][0]; Qd = ah[-1]; zd = 1 - ah / Qd; vd = s1.voltage[k]
    k3 = s3.current > 0.05; ah3 = s3.chgAh[k3] - s3.chgAh[k3][0]; Qc = ah3[-1]; zc = ah3 / Qc; vc = s3.voltage[k3]
    Vd = np.interp(grid, zd[::-1], vd[::-1]); Vc = np.interp(grid, zc, vc)
    I = float(np.median(-s1.current[k]))
    res[T] = dict(Qd=float(Qd), Qc=float(Qc), I=I, Vd=Vd.tolist(), Vc=Vc.tolist())
    h50 = (np.interp(0.5, grid, Vc) - np.interp(0.5, grid, Vd)) / 2
    print(f"{T}: I {I:.3f} A, Qdis {Qd:.3f} Ah, Qchg {Qc:.3f} Ah, half-gap at 50% {h50*1000:.1f} mV, at 30% {(np.interp(.3,grid,Vc)-np.interp(.3,grid,Vd))/2*1000:.1f}, at 70% {(np.interp(.7,grid,Vc)-np.interp(.7,grid,Vd))/2*1000:.1f} mV; V(dis) at 10/50/90%: {np.interp([.1,.5,.9],grid,Vd).round(3).tolist()}")
json.dump(dict(grid=grid.tolist(), branches=res), open(os.path.join(OUT, "uccs_ocv_branches.json"), "w"))