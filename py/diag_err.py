"""Reproduce one failed batch job with the full traceback and the pack state at the failure."""
import sys
import traceback

import numpy as np

import batch_packs as B
import pack_sim as S
import run_pack as R

name = sys.argv[1]
job = [j for j in B.jobs() if j[0].endswith(name)][0]
_, n, sp, bal, ld, seed, split = job
print(job)

# log every phase call so the failing phase is visible
orig = S.PackSim._run_until
def logged(self, t, I, Bc, phase, limit):
    print(f"  t={self.t / 3600:7.2f} h  {phase:15s} len={len(t)}  zmin={self.rec[-1]['z'][:, -1].min() if self.rec else np.nan:.4f}"
          f"  zmax={self.rec[-1]['z'][:, -1].max() if self.rec else np.nan:.4f}"
          f"  Vmin={self.rec[-1]['V'][:, -1].min() if self.rec else np.nan:.4f}  Vmax={self.rec[-1]['V'][:, -1].max() if self.rec else np.nan:.4f}", flush=True)
    return orig(self, t, I, Bc, phase, limit)
S.PackSim._run_until = logged
try:
    R.run(n, sp, bal, ld, seed, split)
    print("no error")
except Exception:
    traceback.print_exc()
