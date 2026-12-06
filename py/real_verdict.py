"""Verdict on the real datasets (supplement 20, registered section 5). Written before any real-data result was seen.
  primary 1  (5S1P, life run): median capacity error over all (reference test, cell), method / accurate <= 0.8 at
             level 2, and per reference test (cell medians) ratio < 1 in >= 8 of 11 tests
  primary 2b (ELERIX, random starts): mean SOC RMSE over starts and signs, ratio <= 0.9 at level 2
  secondary (1) ESSL2 pack capacity error, median over cycles, ratio <= 0.9 at level 2
            (3) no harm: level-0 ratio <= 1.05 per dataset (primary metric of that dataset)
            (4) trend: ratio at level 4 < level 1 and at most one increase over levels 1->2->3->4
  bootstrap 95 % intervals (2,000, seed 20261203): starts (B), reference tests and cells (5S1P), cycles (ESSL2)
Usage: python real_verdict.py [rows.jsonl]  -> results\\eval_real\\verdict.md
"""
import json
import os
import sys

import numpy as np

OUT = r"D:\VirtualBMS\results\eval_real"
METHODS = ["accurate", "common_model", "meandiff", "proposed", "abl_common", "abl_events", "accurate_zero"]
NAMES = dict(accurate="정확한 모델 독립", common_model="공통 모델 독립", meandiff="평균-차이", proposed="제안",
             abl_common="공통 상태만", abl_events="사건 + 용량 비만", accurate_zero="영점 보정 비교")


def by_level(x):
    """x (..., 10 runs ordered (level, sign)) -> (..., 5) mean over signs."""
    x = np.asarray(x, float)
    return x.reshape(x.shape[:-1] + (5, 2)).mean(-1)


def s1p_metric(rows, m, refs=None, cells=None):
    """-> pooled median (5,), per-REF cell medians (11, 5)."""
    q = rows[m]["q_err"]
    ks = sorted(q, key=int) if refs is None else refs
    E = np.stack([by_level(np.asarray(q[str(k)] if str(k) in q else q[k]).T) for k in ks])   # (K, N, 5)
    if cells is not None:
        E = E[:, cells]
    return np.median(E.reshape(-1, 5), 0), np.median(E, 1)


def essl2_metric(rows, m, idx=None):
    E = by_level(np.asarray(rows[m]["pack_q_err"]))           # (cycles, 5)
    if idx is not None:
        E = E[idx]
    return np.median(E, 0)


def b_metric(rows, ds, m, idx=None):
    L = rows[(ds, m)]
    E = by_level(np.asarray([r["soc_rmse"] for r in L]))       # (starts, 5)
    if idx is not None:
        E = E[idx]
    return E.mean(0)


def trend(r):
    inc = int(np.sum(np.diff(r[1:]) > 0))
    return (r[4] < r[1]) and inc <= 1, inc


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "rows.jsonl")
    rows = [json.loads(l) for l in open(path)]
    A5 = {r["method"]: r for r in rows if r["ds"] == "5s1p" and r["mode"] == "A"}
    AE = {r["method"]: r for r in rows if r["ds"] == "essl2" and r["mode"] == "A"}
    B = {}
    for r in rows:
        if r["mode"] == "B":
            B.setdefault((r["ds"], r["method"]), []).append(r)
    for k in B:
        B[k].sort(key=lambda r: (r["test"], r["set"], r["start"]))
    rng = np.random.default_rng(20261203)
    L = ["# 실측 자료 판정 (자동 생성)", ""]
    have = lambda d, m: (m in d) if isinstance(d, dict) and not isinstance(next(iter(d), None), tuple) else ((m) in d)

    # ---------------- primary 1: 5S1P capacity
    if "accurate" in A5 and "proposed" in A5:
        pa, ka = s1p_metric(A5, "accurate"); pp, kp = s1p_metric(A5, "proposed")
        ratio = pp / pa; kr = kp / ka
        n_lt1 = int(np.sum(kr[:, 2] < 1))
        refs = sorted(A5["accurate"]["q_err"], key=int); N = np.asarray(A5["accurate"]["q_err"][refs[0]]).shape[1]
        bs = []
        for _ in range(2000):
            rr = list(rng.choice(refs, len(refs))); cc = rng.integers(0, N, N)
            bs.append(s1p_metric(A5, "proposed", rr, cc)[0][2] / s1p_metric(A5, "accurate", rr, cc)[0][2])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ok = ratio[2] <= 0.8 and n_lt1 >= 8
        L += ["## 주 판정 1: 5S1P 셀별 용량 (수명 실행)", "",
              f"- 용량 오차 중앙값: 정확한 모델 독립 {pa[2]:.2f}%, 제안 {pp[2]:.2f}% (단계 2)",
              f"- 비율 {ratio[2]:.3f} (95% 구간 {lo:.3f}–{hi:.3f}), 기준 0.8 이하",
              f"- 기준 시험별 비율 < 1: {n_lt1}/11, 기준 8회 이상",
              f"- **판정: {'통과' if ok else '불통과'}**",
              "- 단계별 비율: " + ", ".join(f"{x:.3f}" for x in ratio),
              f"- 손해 없음(단계 0 ≤ 1.05): {'통과' if ratio[0] <= 1.05 else '불통과'}; 경향: {'통과' if trend(ratio)[0] else '불통과'} (증가 {trend(ratio)[1]}곳)",
              "- 기준 시험별 비율(단계 2): " + ", ".join(f"{k}:{x:.2f}" for k, x in zip(refs, kr[:, 2])), ""]
        L += ["| 방법 | 용량 오차 중앙값 단계 0 | 1 | 2 | 3 | 4 | 비율 단계 2 |", "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            if m in A5:
                v, _ = s1p_metric(A5, m)
                L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {v[2] / pa[2]:.3f} |")
        L.append("")

    # ---------------- primary 2b: ELERIX SOC
    for ds, title, crit in (("elerix", "주 판정 2(b): ELERIX 셀별 SOC (무작위 시작)", 0.9), ("5s1p", "5S1P 셀별 SOC (무작위 시작, 보고)", None)):
        if (ds, "accurate") in B and (ds, "proposed") in B:
            va, vp = b_metric(B, ds, "accurate"), b_metric(B, ds, "proposed")
            ratio = vp / va; n = len(B[(ds, "accurate")])
            bs = []
            for _ in range(2000):
                idx = rng.integers(0, n, n)
                bs.append(b_metric(B, ds, "proposed", idx)[2] / b_metric(B, ds, "accurate", idx)[2])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            L += [f"## {title}", "", f"- 시작점 {n}개; SOC RMSE 평균: 정확한 모델 독립 {va[2]:.2f}%, 제안 {vp[2]:.2f}% (단계 2)",
                  f"- 비율 {ratio[2]:.3f} (95% 구간 {lo:.3f}–{hi:.3f})" + (f", 기준 {crit} 이하 → **{'통과' if ratio[2] <= crit else '불통과'}**" if crit else ""),
                  "- 단계별 비율: " + ", ".join(f"{x:.3f}" for x in ratio),
                  f"- 손해 없음: {'통과' if ratio[0] <= 1.05 else '불통과'}; 경향: {'통과' if trend(ratio)[0] else '불통과'} (증가 {trend(ratio)[1]}곳)", "",
                  "| 방법 | SOC RMSE 단계 0 | 1 | 2 | 3 | 4 | 비율 단계 2 |", "|---|---|---|---|---|---|---|"]
            for m in METHODS:
                if (ds, m) in B:
                    v = b_metric(B, ds, m)
                    L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {v[2] / va[2]:.3f} |")
            if ds == "elerix":
                for tid, nm in ((1, "SOC 70–30% 반복"), (2, "WLTC")):
                    sub = {k: [r for r in v if r["test"] == tid] for k, v in B.items() if k[0] == ds}
                    a_, p_ = b_metric(sub, ds, "accurate"), b_metric(sub, ds, "proposed")
                    L.append(f"- 시험별({nm}): 비율 단계 2 {p_[2] / a_[2]:.3f}")
            L.append("")

    # ---------------- secondary 1: ESSL2 pack capacity
    if "accurate" in AE and "proposed" in AE:
        va, vp = essl2_metric(AE, "accurate"), essl2_metric(AE, "proposed")
        ratio = vp / va; n = len(AE["accurate"]["pack_q_err"])
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            bs.append(essl2_metric(AE, "proposed", idx)[2] / essl2_metric(AE, "accurate", idx)[2])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L += ["## 부 판정 (1): ESSL2 팩 용량 (수명 실행)", "",
              f"- 완충 사건 {n}회; 팩 용량 오차 중앙값: 정확한 모델 독립 {va[2]:.2f}%, 제안 {vp[2]:.2f}% (단계 2)",
              f"- 비율 {ratio[2]:.3f} (95% 구간 {lo:.3f}–{hi:.3f}), 기준 0.9 이하 → **{'통과' if ratio[2] <= 0.9 else '불통과'}**",
              "- 단계별 비율: " + ", ".join(f"{x:.3f}" for x in ratio),
              f"- 손해 없음: {'통과' if ratio[0] <= 1.05 else '불통과'}; 경향: {'통과' if trend(ratio)[0] else '불통과'} (증가 {trend(ratio)[1]}곳)", "",
              "| 방법 | 팩 용량 오차 단계 0 | 1 | 2 | 3 | 4 | 비율 단계 2 |", "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            if m in AE:
                v = essl2_metric(AE, m)
                L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {v[2] / va[2]:.3f} |")
        L.append("")
    out = os.path.join(OUT, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
