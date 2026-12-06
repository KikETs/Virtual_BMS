"""Compare float32 C results (host_<k>.bin from host_test, or board_<k>.bin read from the board) with the Python float64
reference: SOC (max |diff| over the trace or the 6 checkpoints, in % SOC), capacity, R0 scale, SOP, SOE, balancing.
Usage: python compare.py <dir> host|board"""
import os
import sys

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
NC, T = 12, 3600
NAMES = [(m, t) for m in ("cr", "rm") for t in ("none", "zero", "common", "common_zero", "cm_none")]
RES = np.dtype([("u", "<u4", 8), ("cyc_mean", "<f4"), ("z_chk", "<f4", (6, NC)), ("Q", "<f4", NC), ("rs", "<f4", NC),
                ("sop_d", "<f4"), ("sop_c", "<f4"), ("soe", "<f4"), ("bal", "<f4", NC)])


def main():
    src, kind = sys.argv[1], sys.argv[2]
    for k, (m, t) in enumerate(NAMES):
        ref = np.load(os.path.join(D, f"ref_{m}_{t}.npz"))
        raw = open(os.path.join(src, f"{kind}_{k}.bin"), "rb").read()
        r = np.frombuffer(raw[:RES.itemsize], RES)[0]
        zc = ref["z"][599::600]
        dz_chk = np.max(np.abs(r["z_chk"] - zc)) * 100
        line = f"{m} {t:12s} SOC checkpoints max|d| {dz_chk:.4f} %"
        if len(raw) > RES.itemsize:
            tr = np.frombuffer(raw[RES.itemsize:], "<f4").reshape(T, NC)
            line += f" | trace max|d| {np.max(np.abs(tr - ref['z'])) * 100:.4f} %"
        line += (f" | Q max rel {np.max(np.abs(r['Q'] / ref['Q'] - 1)) * 100:.4f} % | rs max {np.max(np.abs(r['rs'] - ref['rs'])):.2e}"
                 f" | SOP d {r['sop_d']:.3f}/{ref['sop_d']:.3f} c {r['sop_c']:.3f}/{ref['sop_c']:.3f} A"
                 f" | SOE {r['soe']:.3f}/{ref['soe']:.3f} Wh | bal max|d| {np.max(np.abs(r['bal'] - ref['bal'])) * 1e3:.3f} mAh")
        u = r["u"]
        if kind == "board":
            line += f" | cycles mean {r['cyc_mean']:.0f} min {u[2]} max {u[3]} steps {u[1]} | sop {u[4]} soe {u[5]} bal {u[6]} | state {u[7]} B"
        print(line)


if __name__ == "__main__":
    main()
