"""Model-mismatch verdict (supplement 41). Written before any test result was seen.
pack value = mean over 3 starts and 2 signs (per mismatch level, method, variant, current-error level);
pack ratio = numerator / denominator (0/0 -> 1, x/0 -> inf); condition = (pack type, offset variation);
condition ratio = median over the 10 packs.  Metric for the claims: SOC RMSE.
  A1 (main): for M1 and M2 separately, conditions ends {none, top} x park {zero, idle} x {const, rw} (8) at
      current-error level 2: share of (shared / indep) <= 0.8 must be >= 75 %.
  A2 (no harm): for M0, M1 and M2 separately, the 6 pack types (const) at level 0: median of (shared / indep) <= 1.05.
  A3 (value of the shared structure): for M1 and M2 separately, the 8 conditions of A1 at level 2:
      median of (shared / common) <= 0.9.
The method claim passes when A1 and A2 pass at every listed level; A3 is judged separately.
Reported only: A1 share over all 12 conditions, ends 'bottom', levels 1, 3, 4, SOE / SOP / balancing, capacity error.
Bootstrap 95 % intervals (2,000, packs resampled within each condition, seed 20261204), reported only.
Usage: python verdict_mm.py [test.jsonl] -> results\\eval_mm\\verdict.md
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_v3 as BV

D = r"D:\VirtualBMS\results\eval_mm"
METHODS = ["indep", "zero", "common", "shared"]
NAMES = dict(indep="독립 추정", zero="휴지 영점 보정", common="공통 상태 추정", shared="공통 오차 구조 공동 추정")
METRICS = ["soc_rmse", "soe_abs", "sop_d", "sop_c", "bal_mae", "bal_mis", "q_err"]
MNAMES = dict(soc_rmse="SOC RMSE (%)", soe_abs="SOE 절대 오차 (공칭 에너지 대비 %)", sop_d="방전 SOP 절대 오차 (% C, 상한 아닌 시각)",
              sop_c="충전 SOP 절대 오차 (% C, 상한 아닌 시각)", bal_mae="밸런싱 전하 오차 (% Q)", bal_mis="밸런싱 오분류 (%)",
              q_err="용량 오차 (창 끝, %)")
LVN = dict(M0="모델 오차 없음", M1="모델 오차 중간 (3 mV, 20 %)", M2="모델 오차 큼 (6 mV, 30 %)")
ENDN = dict(none="끝단 없음", top="상단 매일", bottom="하단 매일")
PARKN = dict(zero="주차 0 A", idle="대기 전류")


def pack_values(rows, metric):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(metric) is None:
            continue
        acc[(r["level"], r["ci"], r["variant"], r["method"])][r["k"]].append(np.asarray(r[metric], float).reshape(5, 2).mean(1))
    return {key: {k: np.mean(v, 0) for k, v in d.items()} for key, d in acc.items()}


def cond_ratio(pv, lv, ci, var, num, den, rng=None):
    a, b = pv.get((lv, ci, var, num)), pv.get((lv, ci, var, den))
    if not a or not b:
        return None
    ks = sorted(set(a) & set(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.array([np.where(b[k] == 0, np.where(a[k] == 0, 1.0, np.inf), a[k] / b[k]) for k in ks])
    if rng is not None:
        R = R[rng.integers(0, len(R), len(R))]
    return np.median(R, 0)


def conds(ends, variants):
    return [(ci, v) for ci, (en, pa) in enumerate(BV.TYPES) if en in ends for v in variants]


def claim(pv, lv, cs, num, den, el, kind, rng=None):
    M = np.array([cond_ratio(pv, lv, ci, v, num, den, rng=rng)[el] for ci, v in cs])
    return float(np.mean(M <= 0.8)) if kind == "share" else float(np.median(M))


SPECS = [("A1 모델이 틀리면 공통 오차 구조가 오차를 줄인다: 공통 오차 구조 공동 추정 ÷ 독립 추정 (끝단 없음·상단 매일, 단계 2)",
          ["M1", "M2"], conds({"none", "top"}, ["const", "rw"]), "shared", "indep", 2, "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%"),
         ("A2 오차가 없을 때 손해가 없다: 공통 오차 구조 공동 추정 ÷ 독립 추정 (6종류, 단계 0)",
          ["M0", "M1", "M2"], conds({"none", "top", "bottom"}, ["const"]), "shared", "indep", 0, "median", lambda x: x <= 1.05, "중앙값 ≤ 1.05"),
         ("A3 공통 오차 구조가 더하는 몫: 공통 오차 구조 공동 추정 ÷ 공통 상태 추정 (끝단 없음·상단 매일, 단계 2)",
          ["M1", "M2"], conds({"none", "top"}, ["const", "rw"]), "shared", "common", 2, "median", lambda x: x <= 0.9, "중앙값 ≤ 0.9")]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "test.jsonl")
    rows = [r for r in (json.loads(l) for l in open(path)) if "error" not in r]
    pvs = {m: pack_values(rows, m) for m in METRICS}
    L = ["# 모델 오차 조건 판정 (자동 생성)", "", f"행 {len(rows)}개", ""]
    verdict = {}
    for title, lvs, cs, num, den, el, kind, ok, crit in SPECS:
        L += [f"## {title}", "", f"- 기준: {crit} (SOC RMSE, 모델 오차 단계 {', '.join(lvs)} 각각)"]
        allp = True
        for lv in lvs:
            rng = np.random.default_rng(20261204)
            v = claim(pvs["soc_rmse"], lv, cs, num, den, el, kind)
            lo, hi = np.percentile([claim(pvs["soc_rmse"], lv, cs, num, den, el, kind, rng) for _ in range(2000)], [2.5, 97.5])
            p = ok(v); allp &= p
            L.append(f"  - {LVN[lv]}: {v:.3f} (95% 구간 {lo:.3f}–{hi:.3f}) → {'통과' if p else '불통과'}")
        verdict[title[:2]] = allp
        L += [f"- 판정: **{'통과' if allp else '불통과'}**", ""]
    L += [f"## 종합: 방법 주장(A1과 A2) **{'통과' if verdict['A1'] and verdict['A2'] else '불통과'}**, "
          f"A3 **{'통과' if verdict['A3'] else '불통과'}**", ""]
    L += ["## 보고만: A1 비율을 12개 조건 전체로 계산 (단계 2)", ""]
    for lv in ("M1", "M2"):
        L.append(f"- {LVN[lv]}: {claim(pvs['soc_rmse'], lv, conds({'none', 'top', 'bottom'}, ['const', 'rw']), 'shared', 'indep', 2, 'share'):.3f}")
    L.append("")
    for m in METRICS:
        for lv in LEVELS:
            L += [f"## {MNAMES[m]}, {LVN[lv]}: 방식 ÷ 독립 추정 (조건 비율, 단계 0 / 1 / 2 / 3 / 4)", "",
                  "| 끝단 | 주차 | 변동 | " + " | ".join(NAMES[t] for t in METHODS[1:]) + " | 독립 추정 절대값 (단계 2) |",
                  "|---|---|---|" + "---|" * len(METHODS)]
            for ci, (en, pa) in enumerate(BV.TYPES):
                for var in ("const", "rw"):
                    cells = []
                    for t in METHODS[1:]:
                        r = cond_ratio(pvs[m], lv, ci, var, t, "indep")
                        cells.append("–" if r is None else " / ".join(f"{x:.2f}" for x in r))
                    base = pvs[m].get((lv, ci, var, "indep"))
                    cells.append("–" if not base else f"{np.median([x[2] for x in base.values()]):.2f}")
                    L.append(f"| {ENDN[en]} | {PARKN[pa]} | {var} | " + " | ".join(cells) + " |")
            L.append("")
    out = os.path.join(D, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


LEVELS = ["M0", "M1", "M2"]

if __name__ == "__main__":
    main()
