"""Real-data check of the shared SOC-error structure (supplement 41, reported only, no verdict).
Uses real_eval.py (supplement 20) unchanged for data, fitted per-cell models, input grids, runs (current-error levels
0-4 x sign), initial errors, starts and truth:
  ESSL2  mode A: one sequence over cycles >= 14, pack capacity error at every charge-end event
                 (min_j z_j Q_j against the recorded SOH x Qnom), as real_eval.job_A_essl2
  ELERIX mode B: 2 tests x 60 starts, 24 h windows, SOC RMSE after 10 min, as real_eval.job_B
Methods on the fitted per-cell models (no end events, no capacity measurement):
  indep (= real_eval 'accurate'), common (= 'abl_common'), shared (common + P0_zz = p0_zc^2 11' + 0.03^2 I).
Settings: the virtual model-mismatch tuning, level M2 (results\\eval_mm\\selected_r2.json).
Usage: python real_mm.py run | summary   -> results\\eval_real_mm\\rows.jsonl, summary.md
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as ES
import real_data as RD
import real_eval as RE

OUT = r"D:\VirtualBMS\results\eval_real_mm"
SEL = r"D:\VirtualBMS\results\eval_mm\selected_r2.json"
METHODS = ["indep", "common", "shared"]
NAMES = dict(indep="독립 추정", common="공통 상태 추정", shared="공통 오차 구조 공동 추정")
P0_ZI = 0.03


def cfg(method):
    return json.load(open(SEL))[f"M2|{method}"]["cfg"]


def make_filter(bank, method, R, z0, Q0):
    N, Cn = len(bank.params), bank.Qnom
    tune = cfg(method)
    f = ES.JointEKF(bank.params, ES.TablesN(bank.ocv0, bank.M), Cn, Cn, R, z0, np.zeros((R, N)), Q0,
                    common=method != "indep", events=False, capupd=False, tune=tune)
    if method == "shared":
        idx = np.arange(N)
        f.P[:, :N, :N] = tune["p0_zc"] ** 2
        f.P[:, idx, idx] = tune["p0_zc"] ** 2 + P0_ZI ** 2
    return f


def job_A_essl2(method):
    bank = RE.Bank("essl2"); Cn = bank.Qnom
    cyc = [c for c in RD.load_essl2() if c["cycle"] >= 14]
    R, N = len(RE.RUNS), 15
    seeds = [[RE.BASES[0], RE.DS_ID["essl2"], 0, 0, lv, 0 if sg > 0 else 1] for lv, sg in RE.RUNS]
    z0, _ = RE.init_errors(np.full(N, cyc[0]["soc"][0]), seeds)
    f = make_filter(bank, method, R, z0, np.full((R, N), Cn))
    err = []; toff = 0.0
    for c in cyc:
        tg, Ig, Vg = RE.prep("essl2", c["t"], c["I"], c["V"])
        cut, top = RE.detect_events("essl2", c["t"], c["I"], c["V"], tg)
        tg = tg + toff; toff = tg[-1] + RE.ESSL2_GAP
        ia = RE.measured(Ig, Cn)
        rec = []

        def on_step(k):
            if top[k]:
                rec.append(np.min(f.soc() * f.Q, axis=1))
        RE.run_sequence(f, tg, ia, Vg, cut, top, on_step)
        Qt = c["soh"] * Cn
        err += [(np.abs(q / Qt - 1) * 100).tolist() for q in rec]
    return dict(ds="essl2", mode="A", method=method, pack_q_err=err)


_ITEMS = {}


def job_B(args):
    ds, tid, key, i0, s, j, method = args
    if ds not in _ITEMS:
        _ITEMS[ds] = {it[1]: it for it in RE.b_items(ds)}
    _, _, tg, Ig, Vg, zt, Qt, cut, top = _ITEMS[ds][key]
    bank = RE.Bank(ds); Cn = bank.Qnom
    i1 = int(np.searchsorted(tg, tg[i0] + RE.EXCL + RE.SPAN, side="right"))
    t, I, V, z, cu, to = tg[i0:i1], Ig[i0:i1], Vg[:, i0:i1], zt[:, i0:i1], cut[i0:i1], top[i0:i1]
    no = s * 20 + j
    seeds = [[RE.BASES[s], RE.DS_ID[ds], tid, no, lv, 0 if sg > 0 else 1] for lv, sg in RE.RUNS]
    z0, Q0 = RE.init_errors(z[:, 0], seeds, Qt[:, i0])
    ia = RE.measured(I, Cn)
    f = make_filter(bank, method, len(RE.RUNS), z0, Q0)
    grid = np.arange(t[0] + RE.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(len(RE.RUNS)); n = 0

    def on_step(k):
        nonlocal g, se, n
        while g < len(grid) and t[k] >= grid[g]:
            se += np.mean((f.soc() - z[None, :, k]) ** 2, axis=1); n += 1; g += 1
    RE.run_sequence(f, t, ia, V, cu, to, on_step)
    return dict(ds=ds, mode="B", test=tid, key=key, i0=i0, set=s, start=j, method=method, t0=float(t[0]),
                length_h=float((t[-1] - t[0]) / 3600), soc_rmse=(np.sqrt(se / n) * 100).tolist())


def work(job):
    a = time.time()
    try:
        r = job_A_essl2(job[2]) if job[0] == "A" else job_B(job[1:])
        r["sec"] = time.time() - a
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-600:], job=str(job))


def lv_means(x):
    return np.asarray(x, float).reshape(5, 2).mean(1)


def summary():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "rows.jsonl")) if "error" not in json.loads(l)]
    L = ["# 실측 확인: 공통 오차 구조 공동 추정 (보충 41, 보고만)", "", f"행 {len(rows)}개. 설정은 가상 조정의 M2 선택값.", ""]
    L += ["## ELERIX: SOC RMSE (%, 시작 60개의 중앙값; 괄호는 시작별 비율 ÷ 독립 추정의 중앙값)", "",
          "| 시험 | 방식 | 단계 0 | 단계 1 | 단계 2 | 단계 3 | 단계 4 |", "|---|---|---|---|---|---|---|"]
    for tid, name in ((1, "SoC70_30"), (2, "WLTC")):
        by = {m: {(r["set"], r["start"]): lv_means(r["soc_rmse"]) for r in rows if r["mode"] == "B" and r["test"] == tid
                  and r["method"] == m} for m in METHODS}
        ks = sorted(set.intersection(*(set(by[m]) for m in METHODS)))
        for m in METHODS:
            v = np.median([by[m][k] for k in ks], 0)
            rr = np.median([by[m][k] / by["indep"][k] for k in ks], 0)
            L.append(f"| {name} (n={len(ks)}) | {NAMES[m]} | " + " | ".join(f"{a:.2f} ({b:.2f})" for a, b in zip(v, rr)) + " |")
    L += ["", "## ESSL2: 팩 용량 오차 (%, 충전 끝 사건마다 min z·Q 대 기록 SOH; 사건 전체의 중앙값 / 평균)", "",
          "| 방식 | 사건 수 | 단계 0 | 단계 1 | 단계 2 | 단계 3 | 단계 4 |", "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        r = [x for x in rows if x["mode"] == "A" and x["method"] == m]
        if not r:
            continue
        E = np.array([lv_means(e) for e in r[0]["pack_q_err"]])
        L.append(f"| {NAMES[m]} | {len(E)} | " + " | ".join(f"{np.median(E[:, i]):.2f} / {np.mean(E[:, i]):.2f}" for i in range(5)) + " |")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "summary":
        summary(); sys.exit()
    out = os.path.join(OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["ds"], r["mode"], r.get("test"), r.get("set"), r.get("start"), r["method"]))
    jobs = [("A", "essl2", m) for m in METHODS if ("essl2", "A", None, None, None, m) not in done]
    jobs += [("B", d, tid, key, i0, s, j, m) for (d, tid, key, i0, s, j) in RE.b_starts("elerix") for m in METHODS
             if (d, "B", tid, s, j, m) not in done]
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    print(f"real check: {len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "10")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 30 == 0 or i == len(jobs) or r["mode"] == "A":
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr} last {r['ds']} {r['method']} {r['sec']:.0f}s", flush=True)
