"""Real-data SOE (supplements 29 and 37, report only). Life runs as supplement 20 (A): 5S1P full sequence with the
SOC reset at every segment start, ESSL2 cycles 14+ continuous. Treatments of the re-tests on the real cell models:
none = accurate per-cell independent, zero = none + real zeroing rule (supplement 20), common = common offset/gain
states, common_zero, cm_none = common-model independent. Two setting sets: r1 = re-test 1 (eval_v3 selected_r2.json),
r2 = re-test 2 (eval_v4 selected_r2.json), t3 = settings of the registered real-data evaluation (supplement 20,
tuning3 selected_r2.json: none <- accurate, zero <- accurate_zero, common and common_zero <- abl_common, cm_none <- common_model).
Evaluation segments: 5S1P reference discharges 02-12 (first to last sample with I > 0.05 C; ends at the first cell at
3.2 V); ESSL2 discharge runs (I > 0.05 C) of at least 1 h. Evaluation times: segment start + m * 30 min before the
segment end and at least 10 min after the last SOC (re)initialisation.
Truth: recorded energy sum_j int V_j I dt from the evaluation time to the segment end (raw samples, trapezoid).
Estimate: from the estimator state, simulate the estimator's cell models with the recorded future pack current on the
input grid (then the mean current of the last 30 min of the segment, for max(remaining segment time, 1 h) more) until the stop
rule: 5S1P any model cell voltage <= 3.2 V; ESSL2 model pack voltage <= V_stop = median recorded end pack voltage of the
fitting cycles 4-13. Energy = sum over steps of I * sum_j V_j * dt. Not stopped by the end of the extension = censored.
Error: |estimate - truth| / nominal pack energy * 100; nominal = N * Qnom * 3.2 V (ESSL2, LFP), 3.6 V (5S1P, layered).
Usage: python real_soe.py run | dev     (dev = ESSL2 fitting cycles 4-13 only, treatment none, setting r1)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decisions as DC
import real_data as RD
import real_eval as RE

OUT = r"D:\VirtualBMS\results\eval_real_soe"
SETS = {"r1": r"D:\VirtualBMS\results\eval_v3\selected_r2.json", "r2": r"D:\VirtualBMS\results\eval_v4\selected_r2.json",
        "t3": r"D:\VirtualBMS\results\tuning3\selected_r2.json"}
T3KEY = dict(none="accurate", zero="accurate_zero", common="abl_common", common_zero="abl_common", cm_none="common_model")


def get_cfg(setname, treat):
    """t3 = the settings of the registered real-data evaluation (supplement 20), mapped by method."""
    sel = json.load(open(SETS[setname]))
    return sel[T3KEY[treat] if setname == "t3" else treat]["cfg"]
TREAT = {"none": ("accurate", False), "zero": ("accurate", True), "common": ("abl_common", False),
         "common_zero": ("abl_common", True), "cm_none": ("common_model", False)}
VNOM = {"5s1p": 3.6, "essl2": 3.2}
STEP_EVAL = 1800.0


def runs_of(mask):
    k = 0; n = len(mask)
    while k < n:
        if not mask[k]:
            k += 1; continue
        a = k
        while k < n and mask[k]:
            k += 1
        yield a, k - 1


def energy_after(t, I, V, ts, tb):
    """Recorded energy (Wh) from ts to tb on raw samples (trapezoid, start interpolated)."""
    P = I * V.sum(0)
    m = (t > ts) & (t <= tb)
    tt = np.r_[ts, t[m]]; pp = np.r_[np.interp(ts, t, P), P[m]]
    return float(np.trapezoid(pp, tt) / 3600.0)


def advance(s, I, dt):
    Q = s["Q"]
    A = np.exp(-abs(I) * s["gam"] * dt / (3600.0 * Q))
    s["h"] = A * s["h"] - (1 - A) * np.sign(I)
    a1, a2 = np.exp(-dt / s["t1"]), np.exp(-dt / s["t2"])
    s["v1"] = a1 * s["v1"] + s["R1"] * (1 - a1) * I
    s["v2"] = a2 * s["v2"] + s["R2"] * (1 - a2) * I
    s["z"] = s["z"] - I * dt / (3600.0 * Q)


def soe_profile(st, Iseq, dts, stop):
    s = {k: (np.array(v, float, copy=True) if k not in ("T", "rmap") else v) for k, v in st.items()}
    R = s["z"].shape[0]
    E = np.zeros(R); alive = np.ones(R, bool)
    for I, dt in zip(Iseq, dts):
        V = DC._v_after(s, np.full(s["z"].shape, I), dt)
        halt = stop(V)
        E += np.where(alive & ~halt, I * V.sum(axis=1) * dt / 3600.0, 0.0)
        alive &= ~halt
        if not alive.any():
            break
        advance(s, I, dt)
    return E, alive


def future(tg, Ig, k, kb):
    """Recorded future grid current after step k up to the segment end step kb, then the extension."""
    Iseq = list(Ig[k + 1:kb + 1]); dts = list(np.diff(tg[k:kb + 1]))
    dt0 = float(np.median(np.diff(tg)))
    tail = Ig[(tg >= tg[kb] - 1800.0) & (np.arange(len(tg)) <= kb)]
    Iext = float(np.mean(tail[tail > 0])) if np.any(tail > 0) else float(np.mean(Ig[k:kb + 1]))
    next_ = int(max(tg[kb] - tg[k], 3600.0) / dt0)
    return np.r_[Iseq, np.full(next_, Iext)], np.r_[dts, np.full(next_, dt0)]


class Evaluator:
    def __init__(self, f, stop):
        self.f, self.stop, self.rows = f, stop, []

    def at(self, k, tg, Ig, kb, truth, info):
        st = DC.state(self.f)
        Iseq, dts = future(tg, Ig, k, kb)
        E, cens = soe_profile(st, Iseq, dts, self.stop)
        self.rows.append(dict(info, truth=truth, est=E.tolist(), cens=cens.astype(int).tolist()))


def segments_essl2(c):
    """Long discharge runs on the raw cycle record: list of (a, b) raw indices."""
    return [(a, b) for a, b in runs_of(c["I"] > 0.05 * RD.INFO["essl2"]["Qnom"]) if c["t"][b] - c["t"][a] >= 3600.0]


def v_stop_essl2():
    v = []
    for c in RD.load_essl2():
        if 4 <= c["cycle"] <= 13:
            v += [float(c["V"][:, b].sum()) for a, b in segments_essl2(c)]
    return float(np.median(v)), len(v)


def run_essl2(treat, setname, cycles=(14, 10 ** 9)):
    base, zero = TREAT[treat]
    cfg = get_cfg(setname, treat)
    bank = RE.Bank("essl2"); Cn = bank.Qnom
    cyc = [c for c in RD.load_essl2() if cycles[0] <= c["cycle"] <= cycles[1]]
    R, N = len(RE.RUNS), 15
    seeds = [[RE.BASES[0], RE.DS_ID["essl2"], 0, 0, lv, 0 if sg > 0 else 1] for lv, sg in RE.RUNS]
    z0, _ = RE.init_errors(np.full(N, cyc[0]["soc"][0]), seeds)
    f = RE.make_filter(bank, base, R, z0, np.full((R, N), Cn), cfg)
    vstop, _ = v_stop_essl2()
    ev = Evaluator(f, lambda V: V.sum(axis=1) <= vstop)
    toff = 0.0; t_init = None
    for c in cyc:
        tg, Ig, Vg = RE.prep("essl2", c["t"], c["I"], c["V"])
        cut, top = RE.detect_events("essl2", c["t"], c["I"], c["V"], tg)
        traw = c["t"] + toff; tg = tg + toff; toff = tg[-1] + RE.ESSL2_GAP
        if t_init is None:
            t_init = tg[0]
        ia = RE.measured(Ig, Cn)
        if zero:
            ia = RE.zeroing(ia, Ig, tg, Cn)
        plan = []                                               # (eval time, kb, ta_raw, tb_raw)
        for a, b in segments_essl2(c):
            ta, tb = traw[a], traw[b]
            kb = int(np.searchsorted(tg, tb, side="right")) - 1
            plan += [(te, kb, ta, tb) for te in np.arange(ta, tb, STEP_EVAL) if te >= t_init + RE.EXCL]
        p = 0
        def on_step(k):
            nonlocal p
            while p < len(plan) and tg[k] >= plan[p][0]:
                te, kb, ta, tb = plan[p]; p += 1
                if k >= kb:
                    continue
                ev.at(k, tg, Ig, kb, energy_after(traw, c["I"], c["V"], tg[k], tb),
                      dict(seg=c["cycle"], soh=c["soh"], t_rel=float(tg[k] - ta)))
        RE.run_sequence(f, tg, ia, Vg, cut, top, on_step)
    return ev.rows


def run_5s1p(treat, setname):
    base, zero = TREAT[treat]
    cfg = get_cfg(setname, treat)
    bank = RE.Bank("5s1p"); Cn = bank.Qnom; vmin = RD.INFO["5s1p"]["vmin"]
    order, tr, caps = RE.truth_5s1p()
    R, N = len(RE.RUNS), 5
    f = None; ev = None
    for si, n in enumerate(order):
        s = tr[n]["seg"]
        tg, Ig, Vg = RE.prep("5s1p", s["t"], s["I"], s["V"])
        cut, top = RE.detect_events("5s1p", s["t"], s["I"], s["V"], tg)
        ia = RE.measured(Ig, Cn)
        if zero:
            ia = RE.zeroing(ia, Ig, tg, Cn)
        seeds = [[RE.BASES[0], RE.DS_ID["5s1p"], 0, si, lv, 0 if sg > 0 else 1] for lv, sg in RE.RUNS]
        z0, _ = RE.init_errors(np.ones(N), seeds)
        if f is None:
            f = RE.make_filter(bank, base, R, z0, np.full((R, N), Cn), cfg)
            ev = Evaluator(f, lambda V: (V <= vmin).any(axis=1))
        elif not n.endswith("_Char"):
            RE.reset_soc(f, z0)
        plan = []
        if n.startswith("REF_") and n.endswith("_Disc"):
            on = np.where(s["I"] > 0.05 * Cn)[0]
            ta, tb = s["t"][on[0]], s["t"][on[-1]]
            kb = int(np.searchsorted(tg, tb, side="right")) - 1
            plan = [(te, kb, ta, tb) for te in np.arange(ta, tb, STEP_EVAL) if te >= tg[0] + RE.EXCL]
        p = 0
        def on_step(k):
            nonlocal p
            while p < len(plan) and tg[k] >= plan[p][0]:
                te, kb, ta, tb = plan[p]; p += 1
                if k >= kb:
                    continue
                ev.at(k, tg, Ig, kb, energy_after(s["t"], s["I"], s["V"], tg[k], tb),
                      dict(seg=int(n[4:6]), t_rel=float(tg[k] - ta)))
        RE.run_sequence(f, tg, ia, Vg, cut, top, on_step)
    return ev.rows


def work(job):
    ds, treat, setname = job
    a = time.time()
    try:
        rows = run_5s1p(treat, setname) if ds == "5s1p" else run_essl2(treat, setname)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-800:], job=str(job))
    info = RD.INFO[ds]
    return dict(ds=ds, treat=treat, setting=setname, enom=info["N"] * info["Qnom"] * VNOM[ds], evals=rows,
                sec=time.time() - a)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "dev":
        vs, n = v_stop_essl2(); print(f"V_stop {vs:.3f} V from {n} fitting-cycle discharges")
        rows = run_essl2("none", "r1", cycles=(4, 13))
        enom = 15 * 105 * 3.2
        for r in rows:
            e = np.array(r["est"]); print(f"cycle {r['seg']} t {r['t_rel'] / 3600:.2f} h truth {r['truth']:.0f} Wh | "
                                          f"est lv0 {e[0]:.0f} {e[1]:.0f} lv2 {e[4]:.0f} {e[5]:.0f} | cens {sum(r['cens'])}")
        sys.exit()
    out = os.path.join(OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(r["ds"], r["treat"], r["setting"]) for r in map(json.loads, open(out)) if "error" not in r}
    jobs = [(ds, t, s) for ds in ("essl2", "5s1p") for s in SETS for t in TREAT if (ds, t, s) not in done]
    print(f"real SOE: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "20")), maxtasksperchild=1) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s {r['ds']} {r['treat']} {r['setting']} {len(r['evals'])} evals {r['sec']:.0f}s", flush=True)
