"""Re-test 2 verdict: as verdict_v3.py plus H5 (SOP near the ends; both parts must pass):
  H5: ends top x park {zero, idle} x {const, rw} (16 pairs) charge SOP AND ends bottom x park {zero, idle} x
      {const, rw} (16 pairs) discharge SOP: share of (common_zero / none) <= 0.8 >= 75 % in each.
Reads / writes results\\eval_v4. Re-test 1 description follows.
Re-test verdict (supplement 29). Written before any re-test result was seen.
pack value = mean over 3 starts and 2 signs (per method, variant, error level); pack ratio = numerator / denominator
(0/0 -> 1, x/0 -> inf); condition = (pack type, offset variation); condition ratio = median over the 10 packs.
Each claim must pass on BOTH SOC RMSE and SOE absolute error:
  H1: ends none x park zero x {const, rw} = 2 conditions x levels 1-4 (8 pairs): share of (zero / none) <= 0.8 >= 75 %.
  H2: ends top x park {zero, idle} x {const, rw} = 4 conditions x levels 1-4 (16 pairs): median of (common_zero / none) >= 0.9.
  H3: ends none x park idle x {const, rw} (8 pairs): share of (common / none) <= 0.8 >= 75 %.
  H4: ends none x park zero x rw (4 pairs): share of (common_zero / zero) <= 0.8 >= 75 %.
Bootstrap 95 % intervals (2,000, packs resampled within each condition, seed 20261204), reported only.
Usage: python verdict_v3.py [test.jsonl] [long.jsonl]  -> results\\eval_v3\\verdict.md
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_v3 as BV

D = r"D:\VirtualBMS\results\eval_v4"
TREATS = ["none", "zero", "common", "common_zero", "cm_none"]
NAMES = dict(none="처리 없음", zero="휴지 영점 보정", common="공통 상태 추정", common_zero="영점 보정 + 공통 상태",
             cm_none="공통 모델(처리 없음)")
METRICS = ["soc_rmse", "soe_abs", "sop_d", "sop_c", "bal_mae", "bal_mis"]
MNAMES = dict(soc_rmse="SOC RMSE (%)", soe_abs="SOE 절대 오차 (공칭 에너지 대비 %)", sop_d="방전 SOP 절대 오차 (% C, 상한 아닌 시각)",
              sop_c="충전 SOP 절대 오차 (% C, 상한 아닌 시각)", bal_mae="밸런싱 전하 오차 (% Q)", bal_mis="밸런싱 오분류 (%)")
ENDN = dict(none="끝단 없음", top="상단 매일", bottom="하단 매일")
PARKN = dict(zero="주차 0 A", idle="대기 전류")


def pack_values(rows, metric):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(metric) is None:
            continue
        acc[(r["ci"], r["variant"], r["method"])][r["k"]].append(np.asarray(r[metric], float).reshape(5, 2).mean(1))
    return {key: {k: np.mean(v, 0) for k, v in d.items()} for key, d in acc.items()}


def cond_ratio(pv, ci, var, num, den, rng=None):
    a, b = pv.get((ci, var, num)), pv.get((ci, var, den))
    if not a or not b:
        return None
    ks = sorted(set(a) & set(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.array([np.where(b[k] == 0, np.where(a[k] == 0, 1.0, np.inf), a[k] / b[k]) for k in ks])
    if rng is not None:
        R = R[rng.integers(0, len(R), len(R))]
    return np.median(R, 0)


def conds(ends, parks, variants):
    return [(ci, v) for ci, (en, pa) in enumerate(BV.TYPES) if en in ends and pa in parks for v in variants]


def claim(pv, cs, num, den, kind, rng=None):
    M = np.array([cond_ratio(pv, ci, v, num, den, rng=rng)[1:] for ci, v in cs])
    return float(np.mean(M <= 0.8)) if kind == "share" else float(np.median(M))


def _both(cs):
    return [("soc_rmse", cs), ("soe_abs", cs)]


# (title, [(metric, conditions), ...] all of which must pass, numerator, denominator, kind, rule, criterion text)
SPECS = [("H1 끝단에 가지 않으면 처리가 필요하다: 휴지 영점 보정 ÷ 처리 없음 (끝단 없음 × 주차 0 A)",
          _both(conds({"none"}, {"zero"}, ["const", "rw"])), "zero", "none", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%, SOC RMSE와 SOE 절대 오차 둘 다"),
         ("H2 매일 완충하면 처리의 이득이 작다: 영점 보정 + 공통 상태 ÷ 처리 없음 (상단 매일)",
          _both(conds({"top"}, {"zero", "idle"}, ["const", "rw"])), "common_zero", "none", "median", lambda x: x >= 0.9, "중앙값 ≥ 0.9, SOC RMSE와 SOE 절대 오차 둘 다"),
         ("H3 주차 중 전류가 0이 아니면 공통 상태 추정만 남는다: 공통 상태 추정 ÷ 처리 없음 (끝단 없음 × 대기 전류)",
          _both(conds({"none"}, {"idle"}, ["const", "rw"])), "common", "none", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%, SOC RMSE와 SOE 절대 오차 둘 다"),
         ("H4 오프셋이 변하면 조합이 낫다: 영점 보정 + 공통 상태 ÷ 휴지 영점 보정 (끝단 없음 × 주차 0 A × 무작위 보행)",
          _both(conds({"none"}, {"zero"}, ["rw"])), "common_zero", "zero", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%, SOC RMSE와 SOE 절대 오차 둘 다"),
         ("H5 끝단 근처의 SOP 오차도 처리로 줄어든다: 영점 보정 + 공통 상태 ÷ 처리 없음 (상단 매일의 충전 SOP, 하단 매일의 방전 SOP)",
          [("sop_c", conds({"top"}, {"zero", "idle"}, ["const", "rw"])), ("sop_d", conds({"bottom"}, {"zero", "idle"}, ["const", "rw"]))],
          "common_zero", "none", "share", lambda x: x >= 0.75, "0.8 이하 비율 ≥ 75%, 상단 충전 SOP와 하단 방전 SOP 둘 다")]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "test.jsonl")
    lpath = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "long.jsonl")
    rows = [r for r in (json.loads(l) for l in open(path)) if "error" not in r]
    pvs = {m: pack_values(rows, m) for m in METRICS}
    L = ["# 재실험 판정 (자동 생성)", ""]
    for title, parts, num, den, kind, ok, crit in SPECS:
        res = []
        for m, cs in parts:
            rng = np.random.default_rng(20261204)
            v = claim(pvs[m], cs, num, den, kind)
            lo, hi = np.percentile([claim(pvs[m], cs, num, den, kind, rng) for _ in range(2000)], [2.5, 97.5])
            res.append((m, v, lo, hi, ok(v)))
        passed = all(x[4] for x in res)
        L += [f"## {title}", "", f"- 기준: {crit} → **{'통과' if passed else '불통과'}**"]
        L += [f"  - {MNAMES[m]}: {v:.3f} (95% 구간 {lo:.3f}–{hi:.3f}) → {'통과' if p else '불통과'}" for m, v, lo, hi, p in res]
        L.append("")
    for m in METRICS:
        L += [f"## {MNAMES[m]}: 처리 방식 ÷ 처리 없음 (단계 1–4 조건 비율의 중앙값; 괄호는 단계 0)", "",
              "| 끝단 | 주차 | 변동 | " + " | ".join(NAMES[t] for t in TREATS) + " |", "|---|---|---|" + "---|" * len(TREATS)]
        for ci, (en, pa) in enumerate(BV.TYPES):
            for var in ("const", "rw"):
                cells = []
                for t in TREATS:
                    r = cond_ratio(pvs[m], ci, var, t, "none")
                    cells.append("–" if r is None else f"{np.median(r[1:]):.3f} ({r[0]:.2f})")
                L.append(f"| {ENDN[en]} | {PARKN[pa]} | {var} | " + " | ".join(cells) + " |")
        L.append("")
        L += [f"### {MNAMES[m]} 절대값 (팩 값 중앙값, 단계 2)", "", "| 끝단 | 주차 | 변동 | " + " | ".join(NAMES[t] for t in TREATS) + " |",
              "|---|---|---|" + "---|" * len(TREATS)]
        for ci, (en, pa) in enumerate(BV.TYPES):
            for var in ("const", "rw"):
                L.append(f"| {ENDN[en]} | {PARKN[pa]} | {var} | " + " | ".join(
                    f"{np.median([x[2] for x in pvs[m][(ci, var, t)].values()]):.2f}" if (ci, var, t) in pvs[m] else "–" for t in TREATS) + " |")
        L.append("")
    # SOP cap shares
    L += ["## SOP 상한 비율 (평가 시각 중 정답이 상한인 비율 %, 그중 추정도 상한인 비율 %, 단계 2)", "",
          "| 끝단 | 주차 | 방전 정답 상한 | 충전 정답 상한 | " + " | ".join(f"{NAMES[t]} 방전/충전 추정 상한" for t in TREATS) + " |",
          "|---|---|---|---|" + "---|" * len(TREATS)]
    for ci, (en, pa) in enumerate(BV.TYPES):
        sub = [r for r in rows if r["ci"] == ci and r["variant"] == "const"]
        dcap = np.mean([r["sop_d_cap"] for r in sub if r["method"] == "none"]) if sub else np.nan
        ccap = np.mean([r["sop_c_cap"] for r in sub if r["method"] == "none"]) if sub else np.nan
        cells = []
        for t in TREATS:
            def m2(key):
                v = [np.asarray(r[key], float).reshape(5, 2).mean(1)[2] for r in sub if r["method"] == t and r.get(key) is not None]
                return f"{np.mean(v):.0f}" if v else "–"
            cells.append(f"{m2('sop_d_estcap')}/{m2('sop_c_estcap')}")
        L.append(f"| {ENDN[en]} | {PARKN[pa]} | {dcap:.0f} | {ccap:.0f} | " + " | ".join(cells) + " |")
    L.append("")
    # secondary: 72 h windows
    if os.path.exists(lpath):
        lrows = [r for r in (json.loads(l) for l in open(lpath)) if "error" not in r]
        nb = max(len(r["bin_rmse"]) for r in lrows)
        L += ["## 보조: 72시간 구간의 6시간별 SOC RMSE (끝단 없음 팩, 단계 2, 팩 중앙값, %)", "",
              "| 주차 | 변동 | 방식 | " + " | ".join(f"{6 * b}–{6 * b + 6} h" for b in range(nb)) + " |", "|---|---|---|" + "---|" * nb]
        for ci, (en, pa) in enumerate(BV.TYPES):
            if en != "none":
                continue
            for var in ("const", "rw"):
                for t in TREATS:
                    sub = [r for r in lrows if r["ci"] == ci and r["variant"] == var and r["method"] == t]
                    cells = []
                    for b in range(nb):
                        v = [np.asarray(r["bin_rmse"][b], float).reshape(5, 2).mean(1)[2] for r in sub if r["bin_rmse"][b] is not None]
                        cells.append(f"{np.median(v):.2f}" if v else "–")
                    L.append(f"| {PARKN[pa]} | {var} | {NAMES[t]} | " + " | ".join(cells) + " |")
    out = os.path.join(D, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
