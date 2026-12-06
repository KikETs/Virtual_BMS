"""Verdict calculation for the virtual test packs (section 5, 3.1, supplements 12 and 15).
Per pack value = mean over the 3 starts and the 2 offset signs of the window SOC RMSE (per method, per error level).
Pack ratio = method / accurate independent; condition ratio = median of the 10 pack ratios.
Primary 2(a): share of the 216 (level 1-4, condition) pairs with condition ratio <= 0.8 must be >= 75 %.
Secondary on the virtual pack: (2) gain with common error > gain without (gain = 1 - median condition ratio;
levels 1-4 pooled vs level 0); (3) no harm: median condition ratio at level 0 <= 1.05; (4) trend: median ratio at
level 4 < level 1 and at most one increase over 1->2->3->4. Bootstrap 95 % intervals (2,000, resampling packs within
each condition) are reported only. The balancing-current-ratio method is judged on active-balancing conditions only.
Usage: python verdict_virtual.py [B.jsonl] [A.jsonl]  -> writes results\\eval_virtual\\verdict.md
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

D = r"D:\VirtualBMS\results\eval_virtual"
METHODS = ["accurate", "common_model", "meandiff", "tang", "proposed", "abl_common", "abl_events", "accurate_zero"]
NAMES = dict(accurate="정확한 모델 독립", common_model="공통 모델 독립", meandiff="평균-차이", tang="밸런싱 전류 비율",
             proposed="제안", abl_common="공통 상태 절제", abl_events="사건 + 용량 비 절제", accurate_zero="영점 보정 비교")


def load(path):
    return [json.loads(l) for l in open(path)]


def pack_values(rows, key="soc_rmse", sets=(0, 1, 2)):
    """-> {method: {(ci, k): array(5 levels)}} averaged over starts and signs."""
    acc = defaultdict(lambda: defaultdict(list))
    cond = {}
    for r in rows:
        if r["set"] not in sets:
            continue
        v = np.asarray(r[key]).reshape(5, 2).mean(1)            # runs ordered (level, sign +/-)
        acc[r["method"]][(r["ci"], r["k"])].append(v)
        cond[r["ci"]] = r["cond"]
    out = {m: {pk: np.mean(v, 0) for pk, v in d.items()} for m, d in acc.items()}
    return out, cond


def cond_ratios(pv, m, base="accurate", rng=None):
    """-> {ci: array(5)} median over packs of pack ratios; with rng, packs resampled within each condition."""
    by = defaultdict(list)
    for (ci, k), v in pv[m].items():
        if (ci, k) in pv[base]:
            by[ci].append(v / pv[base][(ci, k)])
    out = {}
    for ci, L in by.items():
        A = np.array(L)
        if rng is not None:
            A = A[rng.integers(0, len(A), len(A))]
        out[ci] = np.median(A, 0)
    return out


def stats(cr, cis=None):
    cis = sorted(cr) if cis is None else [c for c in sorted(cr) if c in cis]
    M = np.array([cr[c] for c in cis])                          # (conditions, 5 levels)
    share = np.mean(M[:, 1:] <= 0.8)
    share2 = np.mean(M[:, 2] <= 0.8)
    med = np.median(M, 0)
    gain_err, gain_0 = 1 - np.median(M[:, 1:]), 1 - med[0]
    inc = int(np.sum(np.diff(med[1:]) > 0))
    return dict(n=len(cis), share=share, share2=share2, med=med, gain_err=gain_err, gain_0=gain_0,
                harm_ok=med[0] <= 1.05, trend_ok=(med[4] < med[1]) and inc <= 1, inc=inc,
                gain_ok=gain_err > gain_0)


def boot(pv, m, cis=None, n=2000, seed=20261203):
    rng = np.random.default_rng(seed)
    S = [stats(cond_ratios(pv, m, rng=rng), cis) for _ in range(n)]
    f = lambda key: np.percentile([s[key] for s in S], [2.5, 97.5])
    return dict(share=f("share"), share2=f("share2"), med=np.percentile([s["med"] for s in S], [2.5, 97.5], axis=0))


def main():
    bpath = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "B.jsonl")
    apath = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "A.jsonl")
    rows = load(bpath)
    pv, cond = pack_values(rows)
    L = [f"# 가상 시험용 팩 판정 (자동 생성, {os.path.basename(bpath)})", ""]
    npk = {m: len(pv.get(m, {})) for m in METHODS}
    L.append(f"팩 수(방법별): {npk}")
    L.append("")
    P = stats(cond_ratios(pv, "proposed"))
    B = boot(pv, "proposed")
    L += ["## 주 판정 2(a): 제안 ÷ 정확한 모델 독립 (SOC RMSE)", "",
          f"- 단계 1–4 × 조건 {P['n']} 중 비율 0.8 이하의 비율: **{P['share']*100:.1f}%** "
          f"(95% 구간 {B['share'][0]*100:.1f}–{B['share'][1]*100:.1f}%) → 기준 75%: **{'통과' if P['share'] >= 0.75 else '불통과'}**",
          f"- 단계 2만: {P['share2']*100:.1f}% (95% 구간 {B['share2'][0]*100:.1f}–{B['share2'][1]*100:.1f}%)",
          "- 단계별 조건 비율의 중앙값: " + ", ".join(
              f"단계 {i} {P['med'][i]:.3f} ({B['med'][0][i]:.3f}–{B['med'][1][i]:.3f})" for i in range(5)), "",
          "## 부 판정 (가상 팩)", "",
          f"- (2) 공통 전류 오차가 있을 때의 이득 {P['gain_err']:.3f} > 없을 때 {P['gain_0']:.3f}: **{'통과' if P['gain_ok'] else '불통과'}** "
          "(이득 = 1 − 조건 비율의 중앙값, 단계 1–4를 합친 값 대 단계 0; 계산 방식은 등록 문구를 이렇게 읽은 것)",
          f"- (3) 손해 없음: 단계 0 비율 중앙값 {P['med'][0]:.3f} ≤ 1.05: **{'통과' if P['harm_ok'] else '불통과'}**",
          f"- (4) 경향: 단계 4 {P['med'][4]:.3f} < 단계 1 {P['med'][1]:.3f}, 증가 {P['inc']}곳: **{'통과' if P['trend_ok'] else '불통과'}**", ""]
    # all methods vs accurate
    L += ["## 모든 방법 ÷ 정확한 모델 독립 (보고)", "",
          "| 방법 | 단계 0 | 1 | 2 | 3 | 4 | 단계 1–4에서 0.8 이하 |", "|---|---|---|---|---|---|---|"]
    active = {c for c, d in cond.items() if d["bal"] == "active"}
    for m in METHODS[1:]:
        if m not in pv:
            continue
        cis = active if m == "tang" else None
        s = stats(cond_ratios(pv, m), cis)
        L.append(f"| {NAMES[m]}{' (능동 밸런싱만)' if m == 'tang' else ''} | " +
                 " | ".join(f"{x:.3f}" for x in s["med"]) + f" | {s['share']*100:.1f}% |")
    # absolute values
    L += ["", "## SOC RMSE 절대값 (팩 값의 중앙값, %)", "", "| 방법 | 단계 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        if m in pv:
            A = np.median(np.array(list(pv[m].values())), 0)
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in A) + " |")
    # breakdowns for the proposed method
    L += ["", "## 제안 ÷ 정확한 모델 독립: 조건 요인별 (단계 1–4에서 0.8 이하 비율 / 단계 2 중앙값)", ""]
    cr = cond_ratios(pv, "proposed")
    for fac in ("n", "spread", "bal", "load"):
        vals = sorted({cond[c][fac] for c in cond}, key=str)
        parts = []
        for v in vals:
            cis = {c for c in cond if cond[c][fac] == v}
            s = stats(cr, cis)
            parts.append(f"{v}: {s['share']*100:.0f}% / {s['med'][2]:.3f}")
        L.append(f"- {fac}: " + "; ".join(parts))
    L += ["", "## 시작점 묶음별 (제안, 단계 1–4에서 0.8 이하 비율)", ""]
    for s_ in range(3):
        pvs, _ = pack_values(rows, sets=(s_,))
        if "proposed" in pvs and "accurate" in pvs:
            L.append(f"- 묶음 {s_ + 1}: {stats(cond_ratios(pvs, 'proposed'))['share']*100:.1f}%")
    # capacity at window end
    qv, _ = pack_values(rows, key="q_err")
    L += ["", "## 구간 끝 용량 오차 (B, 팩 값의 중앙값, %)", "", "| 방법 | 단계 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        if m in qv:
            A = np.median(np.array(list(qv[m].values())), 0)
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in A) + " |")
    if os.path.exists(apath):
        ar = load(apath)
        av, _ = pack_values(ar, key="q_err", sets=(0,))
        sv, _ = pack_values(ar, key="soc_rmse", sets=(0,))
        L += ["", f"## 수명 실행 (A, 팩 수 {len(av.get('accurate', {}))}): 끝 용량 오차 / SOC RMSE, 팩 값의 중앙값 (%)", "",
              "| 방법 | 용량 단계 0 | 1 | 2 | 3 | 4 | 용량 비율 단계 2 | SOC 단계 2 |", "|---|---|---|---|---|---|---|---|"]
        for m in METHODS:
            if m in av:
                A = np.median(np.array(list(av[m].values())), 0)
                r2 = np.median([v[2] / av["accurate"][pk][2] for pk, v in av[m].items() if pk in av["accurate"]])
                S2 = np.median(np.array(list(sv[m].values())), 0)[2]
                L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.2f}" for x in A) + f" | {r2:.3f} | {S2:.2f} |")
    out = os.path.join(D, "verdict.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
