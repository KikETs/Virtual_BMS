"""POST HOC: true SOC range of the ends-none x park-zero test packs (re-test 1 vs re-test 2), to see why the level-0
error of 'none' differs between the two pack sets. Whole pack, true cell SOC only (no estimator)."""
import sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V3, eval_v4 as V4, eval_core as EC

for name, pk in (("v3", V3.packs("test")), ("v4", V4.packs("test"))):
    for (p, ci, k, en, pa) in pk:
        if (en, pa) != ("none", "zero"):
            continue
        d = EC.load_pack(p); z = d["z"]
        zm = z.mean(0)
        print(f"{name} p{k}: mean SOC {zm.mean():.3f}, min {z.min():.3f}, max {z.max():.3f}, "
              f"time with pack mean in 0.35-0.90 {np.mean((zm > 0.35) & (zm < 0.90)) * 100:.0f} %, "
              f"cell spread {np.mean(z.max(0) - z.min(0)):.3f}, Q spread {np.ptp(d['Q']) / np.mean(d['Q']) * 100:.1f} %")
