"""Summary of the real-data SOE runs (supplement 37, report only) -> results\\eval_real_soe\\summary.md.
Per evaluation: absolute error |est - truth| / nominal pack energy * 100 and signed error (est - truth), per run;
level value = mean over the two signs. Tables: median over evaluations per level; ratio treatment / none of those
medians; signed median at levels 0 and 2; censored share. ESSL2 also by life thirds (cycle order), 5S1P by reference test.
"""
import json
import os

import numpy as np

D = r"D:\VirtualBMS\results\eval_real_soe"
TREATS = ["none", "zero", "common", "common_zero", "cm_none"]
NAMES = dict(none="처리 없음", zero="휴지 영점 보정", common="공통 상태 추정", common_zero="영점 보정 + 공통 상태", cm_none="공통 모델(처리 없음)")
SETN = dict(t3="실측 평가 설정(보충 20)", r1="재실험 1 설정", r2="재실험 2 설정")
DSN = dict(essl2="ESSL2 (LFP 15S, 50 A 방전, 팩 전압 정지)", **{"5s1p": "5S1P (층상 5S, 기준 시험 방전, 셀 3.2 V 정지)"})


def arrays(ev, enom):
    tr = np.array([e["truth"] for e in ev]); est = np.array([e["est"] for e in ev])
    s = (est - tr[:, None]) / enom * 100
    return np.abs(s).reshape(len(ev), 5, 2).mean(2), s.reshape(len(ev), 5, 2).mean(2), np.array([e["cens"] for e in ev])


def main():
    rows = {(r["ds"], r["setting"], r["treat"]): r for r in map(json.loads, open(os.path.join(D, "rows.jsonl"))) if "error" not in r}
    L = ["# 실측 SOE (보고만, 자동 생성)", ""]
    for ds in ("essl2", "5s1p"):
        for st in ("t3", "r1", "r2"):
            have = [t for t in TREATS if (ds, st, t) in rows]
            if not have:
                continue
            enom = rows[(ds, st, have[0])]["enom"]; nev = len(rows[(ds, st, have[0])]["evals"])
            L += [f"## {DSN[ds]}, {SETN[st]} (평가 {nev}개, 공칭 에너지 {enom:.0f} Wh)", "",
                  "| 방식 | 단계 0 | 단계 1 | 단계 2 | 단계 3 | 단계 4 | ÷ 처리 없음 (단계 1–4) | 부호 오차 단계 0 / 2 | 미정지 % |", "|---|---|---|---|---|---|---|---|---|"]
            base = None
            for t in have:
                a, s, c = arrays(rows[(ds, st, t)]["evals"], enom)
                med = np.median(a, 0)
                if t == "none":
                    base = med
                rat = " ".join(f"{x:.2f}" for x in med[1:] / base[1:]) if base is not None else "–"
                L.append(f"| {NAMES[t]} | " + " | ".join(f"{x:.2f}" for x in med) + f" | {rat} | {np.median(s[:, 0]):+.2f} / {np.median(s[:, 2]):+.2f} | {c.mean() * 100:.1f} |")
            L.append("")
            # breakdown
            if ds == "essl2":
                L += ["단계 2 절대 오차 중앙값, 수명 3등분(주기 순서):", "", "| 방식 | 앞 1/3 | 가운데 1/3 | 뒤 1/3 |", "|---|---|---|---|"]
                for t in have:
                    ev = rows[(ds, st, t)]["evals"]; a, _, _ = arrays(ev, enom)
                    cyc = np.array([e["seg"] for e in ev]); q = np.quantile(cyc, [1 / 3, 2 / 3])
                    parts = [a[cyc <= q[0], 2], a[(cyc > q[0]) & (cyc <= q[1]), 2], a[cyc > q[1], 2]]
                    L.append(f"| {NAMES[t]} | " + " | ".join(f"{np.median(p):.2f}" for p in parts) + " |")
            else:
                ks = sorted({e["seg"] for e in rows[(ds, st, have[0])]["evals"]})
                L += ["단계 2 절대 오차 중앙값, 기준 시험별:", "", "| 방식 | " + " | ".join(f"REF{k:02d}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
                for t in have:
                    ev = rows[(ds, st, t)]["evals"]; a, _, _ = arrays(ev, enom); seg = np.array([e["seg"] for e in ev])
                    L.append(f"| {NAMES[t]} | " + " | ".join(f"{np.median(a[seg == k, 2]):.2f}" for k in ks) + " |")
            L.append("")
    open(os.path.join(D, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
