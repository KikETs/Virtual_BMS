"""Summary of the convergence-exclusion sensitivity (supplement 17; reported only, verdict stays at 10 min).
Same calculation as verdict_virtual.py, applied to the 0 / 10 / 30 min scores in sens_excl.jsonl.
Usage: python sens_summary.py [sens_excl.jsonl]  -> results\\eval_virtual\\sens_excl.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdict_virtual as VV

D = VV.D


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "sens_excl.jsonl")
    raw = VV.load(path)
    L = ["# 수렴 제외 시간 민감도 (보고용, 판정은 10분 기준)", "",
         f"작업 수 {len(raw) // len(VV.METHODS)}", "",
         "| 제외 시간 | 방법 | 단계 0 | 1 | 2 | 3 | 4 | 단계 1–4에서 0.8 이하 |", "|---|---|---|---|---|---|---|---|"]
    for ex in ("0", "10", "30"):
        rows = [dict(r, soc_rmse=r["soc_rmse"][ex]) for r in raw]
        pv, cond = VV.pack_values(rows)
        active = {c for c, d in cond.items() if d["bal"] == "active"}
        for m in VV.METHODS[1:]:
            if m not in pv:
                continue
            s = VV.stats(VV.cond_ratios(pv, m), active if m == "tang" else None)
            L.append(f"| {ex}분 | {VV.NAMES[m]} | " + " | ".join(f"{x:.3f}" for x in s["med"]) +
                     f" | {s['share']*100:.1f}% |")
    out = os.path.join(D, "sens_excl.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
