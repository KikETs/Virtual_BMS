import sys, time, traceback, numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import lfp_cell as L, fit_lfp as Fm
for x in ([0.0118687,-0.267866,-0.943385,-1.4003,0.0108332,0.652184,2.24711], [0.010, 0, 0, 0, 0, np.log10(50), np.log10(50)]):
    t0 = time.time()
    try:
        Vs = L.simulate(Fm.theta_of(x), Fm.T, Fm.I)
        ok = np.isfinite(Vs); n = int(ok.sum())
        print(f"x={np.round(x,3).tolist()} solve {time.time()-t0:.1f}s valid {ok.mean():.3f} stop at idx {n} of {len(Vs)} (t={Fm.T[min(n,len(Vs)-1)]-Fm.T[0]:.0f}s), RMSE {np.sqrt(np.mean((Vs[ok]-Fm.V[ok])**2))*1000:.1f} mV, last V {Vs[ok][-3:]}")
    except Exception:
        traceback.print_exc()