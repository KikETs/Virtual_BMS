"""Split the board dump fw/out/res.bin (result_t g_res[2][10], pass 0 cold and pass 1 warm) into
board_out/pass<p>/board_<k>.bin for compare.py, and print the per-configuration timing table (pass 1) and the
pass 0 / pass 1 difference. misc.bin = g_sysclk, g_stack_used, g_cyc_ovh, g_status.
Usage: python board_split.py <dir containing res.bin and misc.bin>"""
import os
import sys

import numpy as np

import compare as C

D = os.path.dirname(os.path.abspath(__file__))


def main():
    src = sys.argv[1]
    raw = open(os.path.join(src, "res.bin"), "rb").read()
    sysclk, stack, ovh, status = np.frombuffer(open(os.path.join(src, "misc.bin"), "rb").read(), "<u4")
    n = C.RES.itemsize
    assert len(raw) == 2 * len(C.NAMES) * n, (len(raw), n)
    r = np.frombuffer(raw, C.RES).reshape(2, len(C.NAMES))
    for p in range(2):
        out = os.path.join(D, "board_out", f"pass{p}")
        os.makedirs(out, exist_ok=True)
        for k in range(len(C.NAMES)):
            open(os.path.join(out, f"board_{k}.bin"), "wb").write(r[p, k].tobytes())
    mhz = sysclk / 1e6
    print(f"sysclk {sysclk} Hz, stack used {stack} B, empty measurement {ovh} cycles, status {status:#x}")
    print("config | steps | step cycles mean min max | step us mean max | SOP SOE balancing cycles | state B | pass0 mean / pass1 mean")
    for k, (m, t) in enumerate(C.NAMES):
        a, b = r[1, k], r[0, k]
        u = a["u"]
        print(f"{m} {t:12s} | {u[1]} | {a['cyc_mean']:.0f} {u[2]} {u[3]} | {a['cyc_mean'] / mhz:.1f} {u[3] / mhz:.1f}"
              f" | {u[4]} {u[5]} {u[6]} | {u[7]} | {b['cyc_mean'] / a['cyc_mean']:.4f}")


if __name__ == "__main__":
    main()
