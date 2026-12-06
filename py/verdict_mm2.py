"""Model-mismatch verdict 2 (supplement 44). Written before any test result was seen.
Same definitions and criteria as verdict_mm.py (supplement 41), with the new method 'shared_cpn' as the numerator:
  A1: M1 and M2, ends {none, top} x park x {const, rw} (8 conditions), level 2: share of (shared_cpn / indep) <= 0.8
      must be >= 75 %.
  A2: M0, M1 and M2, the 6 pack types (const), level 0: median of (shared_cpn / indep) <= 1.05.
  A3: M1 and M2, the 8 conditions of A1, level 2: median of (shared_cpn / common) <= 0.9.
The method claim passes when A1 and A2 pass at every listed level; A3 is judged separately.
Reported only: the same three quantities for the supplement-41 method 'shared' on the new packs, shared_cpn / shared
by level, A1 over all 12 conditions, SOE / SOP / balancing / capacity tables, bootstrap 95 % intervals.
Usage: python verdict_mm2.py [test.jsonl] -> results\\eval_mm2\\verdict.md
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_v3 as BV
import verdict_mm as V

D = r"D:\VirtualBMS\results\eval_mm2"
METHODS = ["indep", "zero", "common", "shared", "shared_cpn"]
NAMES = dict(V.NAMES, shared="공통 오차 구조 공동 추정(보충 41)", shared_cpn="공통 전류 잡음을 둔 공통 오차 구조 공동 추정")
A1C = V.conds({"none", "top"}, ["const", "rw"])
A2C = V.conds({"none", "top", "bottom"}, ["const"])
ALL12 = V.conds({"none", "top", "bottom"}, ["const", "rw"])


def specs(num):
    return [("A1", ["M1", "M2"], A1C, num, "indep", 2, "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%"),
            ("A2", ["M0", "M1", "M2"], A2C, num, "indep", 0, "median", lambda x: x <= 1.05, "중앙값 ≤ 1.05"),
            ("A3", ["M1", "M2"], A1C, num, "common", 2, "median", lambda x: x <= 0.9, "중앙값 ≤ 0.9")]


def judge(pv, num, L, boot=True):
    verdict = {}
    for name, lvs, cs, n_, den, el, kind, ok, crit in specs(num):
        L.append(f"### {name}: {NAMES[num]} ÷ {NAMES[den]}, 단계 {el}, 기준 {crit}")
        allp = True
        for lv in lvs:
            v = V.claim(pv, lv, cs, n_, den, el, kind)
            ci = ""
            if boot:
                rng = np.random.default_rng(20261204)
                lo, hi = np.percentile([V.claim(pv, lv, cs, n_, den, el, kind, rng) for _ in range(2000)], [2.5, 97.5])
                ci = f" (95% 구간 {lo:.3f}–{hi:.3f})"
            p = ok(v); allp &= p
            L.append(f"  - {V.LVN[lv]}: {v:.3f}{ci} → {'통과' if p else '불통과'}")
        verdict[name] = allp
        L += [f"- 판정: **{'통과' if allp else '불통과'}**", ""]
    return verdict


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "test.jsonl")
    rows = [r for r in (json.loads(l) for l in open(path)) if "error" not in r]
    pvs = {m: V.pack_values(rows, m) for m in V.METRICS}
    L = ["# 모델 오차 조건 판정 2 (자동 생성, 보충 44)", "", f"행 {len(rows)}개", "", "## 판정: 공통 전류 잡음을 둔 공통 오차 구조 공동 추정", ""]
    vd = judge(pvs["soc_rmse"], "shared_cpn", L)
    L += [f"## 종합: 방법 주장(A1과 A2) **{'통과' if vd['A1'] and vd['A2'] else '불통과'}**, A3 **{'통과' if vd['A3'] else '불통과'}**", ""]
    L += ["## 보고만: 보충 41 방법을 새 팩에서 같은 기준으로 계산", ""]
    judge(pvs["soc_rmse"], "shared", L, boot=False)
    L += ["## 보고만: 새 방법 ÷ 보충 41 방법 (SOC RMSE, 조건 비율의 중앙값, 단계 0 / 2)", ""]
    for lv in V.LEVELS:
        r0 = np.median([V.cond_ratio(pvs["soc_rmse"], lv, ci, v, "shared_cpn", "shared")[0] for ci, v in A2C])
        r2 = np.median([V.cond_ratio(pvs["soc_rmse"], lv, ci, v, "shared_cpn", "shared")[2] for ci, v in ALL12])
        L.append(f"- {V.LVN[lv]}: 단계 0 (6종류) {r0:.3f}, 단계 2 (12조건) {r2:.3f}")
    L += ["", "## 보고만: A1 비율을 12개 조건 전체로 계산 (단계 2)", ""]
    for lv in ("M1", "M2"):
        L.append(f"- {V.LVN[lv]}: {V.claim(pvs['soc_rmse'], lv, ALL12, 'shared_cpn', 'indep', 2, 'share'):.3f}")
    L.append("")
    for m in V.METRICS:
        for lv in V.LEVELS:
            L += [f"## {V.MNAMES[m]}, {V.LVN[lv]}: 방식 ÷ 독립 추정 (조건 비율, 단계 0 / 1 / 2 / 3 / 4)", "",
                  "| 끝단 | 주차 | 변동 | " + " | ".join(NAMES[t] for t in METHODS[1:]) + " | 독립 추정 절대값 (단계 2) |",
                  "|---|---|---|" + "---|" * len(METHODS)]
            for ci, (en, pa) in enumerate(BV.TYPES):
                for var in ("const", "rw"):
                    cells = []
                    for t in METHODS[1:]:
                        r = V.cond_ratio(pvs[m], lv, ci, var, t, "indep")
                        cells.append("–" if r is None else " / ".join(f"{x:.2f}" for x in r))
                    base = pvs[m].get((lv, ci, var, "indep"))
                    cells.append("–" if not base else f"{np.median([x[2] for x in base.values()]):.2f}")
                    L.append(f"| {V.ENDN[en]} | {V.PARKN[pa]} | {var} | " + " | ".join(cells) + " |")
            L.append("")
    out = os.path.join(D, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:45]))


if __name__ == "__main__":
    main()
