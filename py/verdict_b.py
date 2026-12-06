"""Part B verdict (supplement 25). Written before any Part B test result was seen.
pack value = mean over 3 starts and 2 signs (per method, variant, error level); pack ratio = treatment / rest zeroing;
condition = (pack type, offset variation); condition ratio = median over the 10 packs.
  B1: rest 'none' x 2 loads x 3 variations = 6 conditions x levels 1-4 (24 pairs): share of (common / zero) <= 0.8
      must be >= 75 %.
  B2: rest 'daily' x 2 loads x 'const' = 2 conditions x levels 1-4 (8 pairs): median of (common_zero / zero) within
      [0.95, 1.05].
  B3: rest {daily, short} x 2 loads x {sine, rw} = 8 conditions x levels 1-4 (32 pairs): share of
      (common_zero / zero) <= 0.8 must be >= 75 %.
Decisions (SOP discharge / charge, SOE, balancing MAE and misclassification) are reported with the same ratios.
Bootstrap 95 % intervals (2,000, packs resampled within each condition, seed 20261203), reported only.
Usage: python verdict_b.py [test.jsonl]  -> results\\eval_b\\verdict.md
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_b as BB

D = r"D:\VirtualBMS\results\eval_b"
TREATS = ["none", "zero", "topreset", "topreset_lim", "common", "common_zero", "cm_none"]   # topreset_lim: post hoc (supplement 28)
NAMES = dict(none="처리 없음", zero="휴지 영점 보정", topreset="완충 보정", topreset_lim="최고 전압 셀만 완충 보정(사후)", common="공통 상태 추정",
             common_zero="영점 보정 + 공통 상태", cm_none="공통 모델(처리 없음)", meandiff="평균-차이",
             tang="밸런싱 전류 비율", proposed="결합 정보(제안)", abl_events="사건 + 용량 비만")
METRICS = ["soc_rmse", "sop_d", "sop_c", "soe", "soe_abs", "bal_mae", "bal_mis"]   # soe_abs: post hoc (supplement 28)
MNAMES = dict(soc_rmse="SOC RMSE", sop_d="SOP 방전", sop_c="SOP 충전", soe="SOE", soe_abs="SOE 절대 오차(공칭 에너지 대비, 사후)", bal_mae="밸런싱 전하 오차",
              bal_mis="밸런싱 오분류")


def pack_values(rows, metric):
    """-> {(ci, variant, method): {k: array(5)}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(metric) is None:
            continue
        acc[(r["ci"], r["variant"], r["method"])][r["k"]].append(np.asarray(r[metric]).reshape(5, 2).mean(1))
    return {key: {k: np.mean(v, 0) for k, v in d.items()} for key, d in acc.items()}


def cond_ratio(pv, ci, var, num, den="zero", rng=None):
    a, b = pv.get((ci, var, num)), pv.get((ci, var, den))
    if not a or not b:
        return None
    ks = sorted(set(a) & set(b))
    with np.errstate(divide="ignore", invalid="ignore"):          # 0/0 -> 1 (both exact), x/0 -> inf
        R = np.array([np.where(b[k] == 0, np.where(a[k] == 0, 1.0, np.inf), a[k] / b[k]) for k in ks])
    if rng is not None:
        R = R[rng.integers(0, len(R), len(R))]
    return np.median(R, 0)


def conds(rests, variants):
    return [(ci, v) for ci, (ld, rt) in enumerate(BB.TYPES) if rt in rests for v in variants]


def claim(pv, cs, num, kind, rng=None):
    M = np.array([cond_ratio(pv, ci, v, num, rng=rng)[1:] for ci, v in cs])          # (conditions, 4 levels)
    return float(np.mean(M <= 0.8)) if kind == "share" else float(np.median(M))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "test.jsonl")
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if "error" not in r]
    pv = pack_values(rows, "soc_rmse")
    rng = np.random.default_rng(20261203)
    L = ["# 부분 B 판정 (자동 생성)", ""]
    specs = [("B1 휴지 없음: 공통 상태 추정 ÷ 휴지 영점 보정", conds({"none"}, ["const", "sine", "rw"]), "common", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%"),
             ("B2 매일 휴지·일정 오프셋: 조합 ÷ 휴지 영점 보정", conds({"daily"}, ["const"]), "common_zero", "median", lambda x: 0.95 <= x <= 1.05, "중앙값 0.95–1.05"),
             ("B3 오프셋 변동·휴지 있음: 조합 ÷ 휴지 영점 보정", conds({"daily", "short"}, ["sine", "rw"]), "common_zero", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%")]
    for title, cs, num, kind, ok, crit in specs:
        v = claim(pv, cs, num, kind)
        bs = [claim(pv, cs, num, kind, rng) for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L += [f"## {title}", "", f"- 값 {v:.3f} (95% 구간 {lo:.3f}–{hi:.3f}), 기준 {crit} → **{'통과' if ok(v) else '불통과'}**", ""]
    # all treatments, all conditions (SOC and decisions), ratio to rest zeroing, median over levels 1-4
    for metric in METRICS:
        pvm = pack_values(rows, metric)
        L += [f"## {MNAMES[metric]}: 처리 방식 ÷ 휴지 영점 보정 (단계 1–4 조건 비율의 중앙값; 괄호는 단계 0)", "",
              "| 부하 | 휴지 | 변동 | " + " | ".join(NAMES[m] for m in TREATS) + " |", "|---|---|---|" + "---|" * len(TREATS)]
        for ci, (ld, rt) in enumerate(BB.TYPES):
            for var in ("const", "sine", "rw"):
                cells = []
                for m in TREATS:
                    r = cond_ratio(pvm, ci, var, m)
                    cells.append("–" if r is None else f"{np.median(r[1:]):.3f} ({r[0]:.2f})")
                L.append(f"| {ld} | {rt} | {var} | " + " | ".join(cells) + " |")
        L.append("")
    # absolute SOC RMSE
    L += ["## SOC RMSE 절대값 (팩 값 중앙값, 단계 2, %)", "", "| 부하 | 휴지 | 변동 | " + " | ".join(NAMES[m] for m in TREATS) + " |",
          "|---|---|---|" + "---|" * len(TREATS)]
    for ci, (ld, rt) in enumerate(BB.TYPES):
        for var in ("const", "sine", "rw"):
            L.append(f"| {ld} | {rt} | {var} | " + " | ".join(
                f"{np.median([x[2] for x in pv[(ci, var, m)].values()]):.2f}" if (ci, var, m) in pv else "–" for m in TREATS) + " |")
    # Part A: registered methods on daily rest x constant offset, ratio to the accurate baseline (treatment 'none')
    L += ["", "## 부분 A: 등록 방법의 판단 오차 (매일 휴지 × 일정 오프셋, ÷ 처리 없음, 단계 1–4 중앙값)", "",
          "| 방법 | " + " | ".join(MNAMES[x] for x in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for m in ["zero", "topreset", "common", "common_zero", "cm_none", "meandiff", "tang", "proposed", "abl_events"]:
        cells = []
        for metric in METRICS:
            pvm = pack_values(rows, metric)
            rs = [cond_ratio(pvm, ci, "const", m, den="none") for ci, (ld, rt) in enumerate(BB.TYPES) if rt == "daily"]
            rs = [r for r in rs if r is not None]
            cells.append(f"{np.median(np.concatenate([r[1:] for r in rs])):.3f}" if rs else "–")
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    out = os.path.join(D, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
