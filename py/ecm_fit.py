"""Fit the equivalent-circuit model at every (q, r) grid point of the virtual-cell reference tests; write ecm_grid.json.
Reports fit RMSE per point and the spread of the OCV tables across the grid."""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecm as E  # noqa: E402

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(E.ECM_DIR, "char_q*_r*.npz")))
    with Pool(int(os.environ.get("NWORK", "5"))) as pool:
        pts = pool.map(E.fit_point, files)
    ocv = np.array([p["ocv0"] for p in pts]); M = np.array([p["M"] for p in pts])
    zin = (E.ZG >= 0.0) & (E.ZG <= 1.0)
    print(f"OCV0 spread across grid (SOC 0-1): max {np.ptp(ocv[:, zin], 0).max() * 1e3:.1f} mV, mean {np.ptp(ocv[:, zin], 0).mean() * 1e3:.2f} mV; "
          f"M spread max {np.ptp(M[:, zin], 0).max() * 1e3:.1f} mV")
    for p in sorted(pts, key=lambda e: (e["q"], e["r"])):
        pr = p["params"]
        print(f"q {p['q']:.3f} r {p['r']:.2f}  rmse {p['rmse_mV']:5.1f} mV max {p['max_mV']:6.1f}  "
              + " ".join(f"{k} {pr[k]:.4g}" for k in E.PNAMES) + f"  nfev {p['nfev']}")
    qn = [p for p in pts if abs(p["q"] - 1) < 1e-9 and abs(p["r"] - 1) < 1e-9][0]
    out = dict(points=[{k: v for k, v in p.items()} for p in pts], ocv0=ocv.mean(0).tolist(), M=M.mean(0).tolist(),
               Qnom=qn["Q"], nominal=qn["params"])
    json.dump(out, open(os.path.join(E.ECM_DIR, "ecm_grid.json"), "w"))
    print("written", os.path.join(E.ECM_DIR, "ecm_grid.json"))
