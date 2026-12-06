"""Summary of the post-hoc diagnostics (supplement 18). Tuning-pack diagnostics + load breakdown of test (B) results.
Usage: python diag_summary.py  -> results\\diag_events\\summary.md
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_core as EC
import eval_test as ET

D = r"D:\VirtualBMS\results\diag_events"
NAMES = dict(accurate="정확한 모델 독립", abl_common="공통 상태만", proposed="제안", common_model="공통 모델 독립",
             tang="밸런싱 전류 비율", abl_events="사건 + 용량 비만", accurate_zero="영점 보정 비교",
             proposed_ext="제안(사건 외부 적용)", acc_evt="정확 + 실제 사건", acc_orc="정확 + 이상적 사건",
             acc_orc_inf="정확 + 이상적 사건 + 분산 올림", com_orc="공통 상태 + 이상적 사건",
             com_orc_inf="공통 상태 + 이상적 사건 + 분산 올림", acc_orc_all="상한: 모든 셀 이상적 의사 측정")


def lv(x):
    return np.asarray(x).reshape(5, 2).mean(1)


def main():
    rows = [json.loads(l) for l in open(os.path.join(D, "raw.jsonl"))]
    by = defaultdict(dict)
    for r in rows:
        by[r["variant"]][r["pack"]] = r
    packs = sorted(by["accurate"])
    L = [f"# 사후 진단 요약 (보충 18, 조정용 팩 {len(packs)}개)", "",
         "## SOC RMSE: 팩 값 중앙값(%) / 정확한 모델 독립 대비 비율 중앙값", "",
         "| 변형 | 단계 0 | 1 | 2 | 3 | 4 | 비율 0 | 1 | 2 | 3 | 4 | 끝 용량 오차 단계 2 | 보정 상태 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    acc = {p: lv(by["accurate"][p]["soc_rmse"]) for p in packs}
    for v in NAMES:
        if v not in by:
            continue
        ps = [p for p in packs if p in by[v]]
        A = np.array([lv(by[v][p]["soc_rmse"]) for p in ps])
        Rt = np.array([lv(by[v][p]["soc_rmse"]) / acc[p] for p in ps])
        q2 = np.median([lv(by[v][p]["q_err"])[2] for p in ps])
        cal = np.median([np.median(by[v][p]["calib"]) for p in ps])
        L.append(f"| {NAMES[v]} | " + " | ".join(f"{x:.2f}" for x in np.median(A, 0)) + " | " +
                 " | ".join(f"{x:.3f}" for x in np.median(Rt, 0)) + f" | {q2:.2f} | {cal:.1f} |")
    L += ["", "## 사건 시점 (모든 실행·사건을 합친 중앙값, SOC %)", "",
          "| 변형 | 사건 종류 | 사건 수 | 갱신 전 주장 SD | 그 셀 오차 전 | 후 | 모든 셀 평균 오차 전 | 후 |",
          "|---|---|---|---|---|---|---|---|"]
    for v in ("accurate", "proposed_ext", "acc_evt", "acc_orc", "acc_orc_inf", "com_orc", "com_orc_inf", "acc_orc_all"):
        if v not in by:
            continue
        for kind in ("cut", "top"):
            ev = [e for p in by[v] for e in by[v][p]["events"] if e["kind"] == kind]
            if not ev:
                continue
            f = lambda key: np.median(np.concatenate([e[key] for e in ev])) * 100
            L.append(f"| {NAMES[v]} | {'방전 차단' if kind == 'cut' else '완충'} | {len(ev)} | {f('sd'):.2f} | "
                     f"{f('ej0'):.2f} | {f('ej1'):.2f} | {f('ea0'):.2f} | {f('ea1'):.2f} |")
    # load breakdown, tuning packs
    L += ["", "## 부하별 (조정용 팩): 구간 안 사건 수, 기울기 큰 구간 시간 비율, 단계 2 SOC RMSE", ""]
    for load in ("mid", "deep"):
        ps = [p for p in packs if by["accurate"][p]["cond"]["load"] == load]
        r0 = by["accurate"]
        L.append(f"- {load} ({len(ps)}팩): 방전 차단 {np.mean([r0[p]['ncut'] for p in ps]):.1f}회, 완충 "
                 f"{np.mean([r0[p]['ntop'] for p in ps]):.1f}회, SOC 10% 미만·95% 초과 시간 "
                 f"{np.mean([r0[p]['steep'] for p in ps]) * 100:.1f}%; 단계 2 SOC RMSE " +
                 ", ".join(f"{NAMES[v]} {np.median([lv(by[v][p]['soc_rmse'])[2] for p in ps if p in by[v]]):.2f}"
                           for v in ("accurate", "abl_common", "accurate_zero", "acc_orc", "acc_orc_all") if v in by))
    # load breakdown, test (B) results: re-aggregation of finished results
    B = [json.loads(l) for l in open(os.path.join(ET.OUT, "B.jsonl"))]
    pv = defaultdict(lambda: defaultdict(list))
    evn = defaultdict(list)
    seen = set()
    for r in B:
        pv[(r["cond"]["load"], r["method"])][(r["ci"], r["k"])].append(lv(r["soc_rmse"]))
        key = (r["pack"], r["set"])
        if key not in seen:
            seen.add(key)
            evn[r["cond"]["load"]].append((r["pack"], r["t0"]))
    L += ["", "## 부하별 (시험용 팩 B 결과 재집계): 팩 값 중앙값 SOC RMSE (%), 단계 0 / 2", ""]
    for load in ("mid", "deep"):
        parts = []
        for m in ("accurate", "proposed", "abl_common", "accurate_zero"):
            A = np.median(np.array([np.mean(v, 0) for v in pv[(load, m)].values()]), 0)
            parts.append(f"{NAMES[m]} {A[0]:.2f} / {A[2]:.2f}")
        nc = []
        for pk_name, t0 in evn[load]:
            d = np.load(os.path.join(r"D:\VirtualBMS\results\packs\test", pk_name), allow_pickle=False)
            ev = json.loads(str(d["events"]))
            nc.append((sum(1 for e in ev if e["kind"] == "discharge_cutoff" and t0 <= e["t"] <= t0 + 87000),
                       sum(1 for e in ev if e["kind"] == "charge_end" and t0 <= e["t"] <= t0 + 87000)))
        nc = np.array(nc)
        L.append(f"- {load}: " + "; ".join(parts) + f"; 구간당 방전 차단 {nc[:, 0].mean():.2f}회, 완충 {nc[:, 1].mean():.2f}회")
    out = os.path.join(D, "summary.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
