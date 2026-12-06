"""Real-data evaluation (supplement 20). Methods, settings, inputs, events, truth, runs and scoring as registered.
Usage: python real_eval.py run [5s1p|elerix|essl2 ...]   -> results\\eval_real\\rows.jsonl (resumable)
       python real_eval.py check                         -> structure checks only (events, truth), no filters
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecm as E
import estimators as ES
import fit_real as F
import real_data as RD

OUT = r"D:\VirtualBMS\results\eval_real"
SEL = r"D:\VirtualBMS\results\tuning3\selected_r2.json"
METHODS = ["accurate", "common_model", "meandiff", "proposed", "abl_common", "abl_events", "accurate_zero"]
LEVELS = {0: (0.0, 0.0), 1: (0.25, 0.25), 2: (0.5, 0.5), 3: (1.0, 1.0), 4: (2.0, 1.0)}
RUNS = [(lv, sg) for lv in range(5) for sg in (1, -1)]
DS_ID = {"5s1p": 1, "elerix": 2, "essl2": 3}
GRID = {"5s1p": (10.0, 30.0), "elerix": (1.0, 10.0), "essl2": (30.0, 90.0)}     # (input interval, gap limit)
BASES = [20261202, 20261204, 20261205]
EXCL, SPAN, MINLEN = 600.0, 86400.0, 7200.0
ESSL2_GAP = 600.0                                     # assumed rest between ESSL2 cycles (s)


# ---------------------------------------------------------------- models and filters
class Bank:
    def __init__(self, ds):
        g = json.load(open(os.path.join(F.OUT, ds + ".json")))
        self.Qnom = g["Qnom"]
        self.params = [c["params"] for c in g["cells"]]
        self.ocv0 = np.array([c["ocv0"] for c in g["cells"]]); self.M = np.array([c["M"] for c in g["cells"]])


def make_filter(bank, method, R, z0, Q0, tune):
    N, Cn = len(bank.params), bank.Qnom
    tabN = ES.TablesN(bank.ocv0, bank.M)
    p0, tab0 = bank.params[0], ES.Tables(bank.ocv0[0], bank.M[0])
    if method == "meandiff":
        return ES.MeanDiff(p0, tab0, Cn, R, N, z0, Q0, tune=tune)
    base = "accurate" if method == "accurate_zero" else method
    prm, tab, com, evt, cap = dict(accurate=(bank.params, tabN, False, False, False),
                                   common_model=([p0] * N, tab0, False, False, False),
                                   proposed=(bank.params, tabN, True, True, True),
                                   abl_common=(bank.params, tabN, True, False, False),
                                   abl_events=(bank.params, tabN, False, True, True))[base]
    return ES.JointEKF(prm, tab, Cn, Cn, R, z0, np.zeros((R, N)), Q0, common=com, events=evt, capupd=cap, tune=tune)


def reset_soc(f, z0):
    """New segment (5S1P life run): SOC set to z0, SOC/hysteresis covariance and RC states reset; capacity,
    resistance, common states and their covariance are kept."""
    tn = f.tn
    if isinstance(f, ES.MeanDiff):
        zbar = z0.mean(1)
        reset_soc(f.mean, zbar[:, None])
        f.dz = z0 - zbar[:, None]; f.Pz[:] = tn["p0_dz"] ** 2; f.s[:] = 0.0
        return
    N = f.N
    f.x[:, :N] = z0; f.x[:, N:2 * N] = 0.0
    f.v1[:] = 0.0; f.v2[:] = 0.0; f.sQ[:] = 0.0; f.last_evt = None; f.armed[:] = False
    if f.common:
        idx = np.r_[np.arange(N), N + np.arange(N)]
        f.P[:, idx, :] = 0.0; f.P[:, :, idx] = 0.0
        f.P[:, np.arange(N), np.arange(N)] = tn["p0_z"] ** 2
        f.P[:, N + np.arange(N), N + np.arange(N)] = tn["p0_h"] ** 2
    else:
        f.Pb[:] = 0.0; f.Pb[..., 0, 0] = tn["p0_z"] ** 2; f.Pb[..., 1, 1] = tn["p0_h"] ** 2


# ---------------------------------------------------------------- inputs, events, truth
def prep(ds, t, I, V):
    dt, gap = GRID[ds]
    tg, Ig, Vg, ok = F.uniform(t, I, V, dt, gap)
    return tg[ok], Ig[ok], Vg[:, ok]


def detect_events(ds, t, I, V, tg):
    """Registered rules on the recorded data; returns boolean arrays on the input grid tg."""
    info = RD.INFO[ds]; C = info["Qnom"]
    cut = np.zeros(len(tg), bool); top = np.zeros(len(tg), bool)
    def runs(mask):
        k = 0; n = len(mask)
        while k < n:
            if not mask[k]:
                k += 1; continue
            a = k
            while k < n and mask[k]:
                k += 1
            yield a, k - 1
    def mark(arr, te):
        j = int(np.searchsorted(tg, te, side="right")) - 1
        if 0 <= j < len(tg):
            arr[j] = True
    if ds == "essl2":
        for a, b in runs(I > 0.05 * C):
            if t[b] - t[a] >= 3600.0:
                mark(cut, t[b])
        for a, b in runs(I < -0.005 * C):
            if t[b] - t[a] >= 3600.0:
                mark(top, t[b])
        return cut, top
    for a, b in runs(I > 0.05 * C):
        w = (t >= t[b] - 30.0) & (t <= t[b])
        if np.nanmin(V[:, w]) <= info["vmin"] + 0.03:
            mark(cut, t[b])
    for a, b in runs(I < -0.005 * C):                 # supplement 21: a full charge ends with a tapered current
        w = (t >= t[b] - 30.0) & (t <= t[b])
        if abs(I[b]) <= 0.05 * C and np.nanmax(V[:, w]) >= info["vmax"] - 0.03:
            mark(top, t[b])
    return cut, top


def cumq(t, I):
    """Cumulative discharged charge, Ah (trapezoid on the recorded samples)."""
    return np.r_[0.0, np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))] / 3600.0


def truth_5s1p():
    """Per segment: Q (N,) at every recorded sample by throughput interpolation, z (N, T) from 100 %."""
    caps = RD.capacities_5s1p()
    order = RD.order_5s1p()
    segs = {n: RD.load_5s1p(n) for n in order}
    out = {}
    for k in range(1, 12):                                       # RW stage k between measurement k and k+1
        names = [n for n in order if n.startswith(f"RW_{k:02d}_")]
        thr = [np.r_[0.0, np.cumsum(np.abs(0.5 * (s["I"][1:] + s["I"][:-1])) * np.diff(s["t"]))] / 3600.0
               for s in (segs[n] for n in names)]
        tot = sum(x[-1] for x in thr); acc = 0.0
        for n, x in zip(names, thr):
            frac = (acc + x) / tot; acc += x[-1]
            Q = caps[k - 1][:, None] + (caps[k] - caps[k - 1])[:, None] * frac[None, :]
            out[n] = Q
    for k in range(2, 13):
        for tt in ("Disc", "Char"):
            n = f"REF_{k:02d}_{tt}"
            out[n] = np.tile(caps[k - 1][:, None], (1, len(segs[n]["t"])))
    res = {}
    for n in order:
        s = segs[n]; Q = out[n]
        dq = np.c_[np.zeros((5, 1)), (0.5 * (s["I"][1:] + s["I"][:-1]) * np.diff(s["t"]))[None, :] / 3600.0 / Q[:, 1:]]
        # supplement 23: a reference sequence starts at 100 % with the discharge; the charge continues from its end
        z_start = res[n.replace("_Char", "_Disc")]["z"][:, -1:] if n.endswith("_Char") else 1.0
        res[n] = dict(seg=s, Q=Q, z=z_start - np.cumsum(dq, axis=1))
    return order, res, caps


def truth_elerix():
    """-> {test key: dict(seg, z (N,T), Q)} for the two evaluation tests; Q = first complete discharge of test 1."""
    t1 = RD.load_elerix("complete1C")
    q1 = cumq(t1["t"], t1["I"])
    first_dis_end = np.where((t1["I"][:-1] > 1.0) & (t1["I"][1:] <= 1.0))[0][0] + 1
    Q = float(q1[first_dis_end])
    out = {}
    t2 = RD.load_elerix("SoC70_30")
    z_start = 1.0 - q1[-1] / Q
    out["SoC70_30"] = dict(seg=t2, Q=Q, z=np.tile(z_start - cumq(t2["t"], t2["I"]) / Q, (5, 1)))
    t3 = RD.load_elerix("WLTC")
    z_start = 0.70        # supplement 23: the discharge-to-70 % file holds only 1.45 Ah; start set by the protocol
    out["WLTC"] = dict(seg=t3, Q=Q, z=np.tile(z_start - cumq(t3["t"], t3["I"]) / Q, (5, 1)))
    return out, Q


# ---------------------------------------------------------------- runs
def init_errors(z_true, seeds, Q_true=None):
    R, N = len(seeds), len(z_true)
    z0 = np.empty((R, N)); Q0 = None if Q_true is None else np.empty((R, N))
    for r, sd in enumerate(seeds):
        rng = np.random.default_rng(np.random.SeedSequence(sd))
        c = rng.uniform(0.10, 0.20) * rng.choice([-1, 1])
        z0[r] = np.clip(z_true + c + 0.03 * rng.standard_normal(N), 0.0, 1.0)
        if Q_true is not None:
            Q0[r] = Q_true * (1 + rng.uniform(0.05, 0.10, N) * rng.choice([-1, 1], N))
    return z0, Q0


def measured(I, Cn):
    R = len(RUNS)
    ia = np.empty((R, len(I)))
    for r, (lv, sg) in enumerate(RUNS):
        off, gain = LEVELS[lv]
        ia[r] = (1 + gain / 100) * I + sg * off / 100 * Cn
    return ia


def zeroing(ia, I_rec, t, Cn):
    phase = np.where(np.abs(I_rec) < 0.01 * Cn, "rest", "load")
    import eval_virtual as EV
    a, _ = EV.offset_zeroing(ia, ia.copy(), phase, t)
    return a


def run_sequence(f, t, ia, V, cut, top, on_step=None):
    R = ia.shape[0]
    B = np.zeros(V.shape[0])
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ia[:, k], B, np.broadcast_to(V[:, k], (R, V.shape[0])), flags=dict(cut=cut[k], top=top[k]))
        if on_step is not None:
            on_step(k)


def job_A_5s1p(method):
    sel = json.load(open(SEL)); bank = Bank("5s1p"); Cn = bank.Qnom
    order, tr, caps = truth_5s1p()
    R, N = len(RUNS), 5
    f = None; qrec = {}
    for si, n in enumerate(order):
        s = tr[n]["seg"]
        tg, Ig, Vg = prep("5s1p", s["t"], s["I"], s["V"])
        cut, top = detect_events("5s1p", s["t"], s["I"], s["V"], tg)
        ia = measured(Ig, Cn)
        if method == "accurate_zero":
            ia = zeroing(ia, Ig, tg, Cn)
        if n.startswith("REF_") and n.endswith("_Disc"):
            qrec[int(n[4:6])] = (f.Q.copy() if f is not None else np.full((R, N), Cn)).tolist()
        seeds = [[BASES[0], DS_ID["5s1p"], 0, si, lv, 0 if sg > 0 else 1] for lv, sg in RUNS]
        z0, _ = init_errors(np.ones(N), seeds)
        if f is None:
            f = make_filter(bank, method, R, z0, np.full((R, N), Cn), sel[method]["cfg"])
        elif not n.endswith("_Char"):             # supplement 23: the reference charge continues the discharge
            reset_soc(f, z0)
        run_sequence(f, tg, ia, Vg, cut, top)
    q_err = {k: (np.abs(np.array(v) / caps[k - 1][None, :] - 1) * 100).tolist() for k, v in qrec.items()}
    return dict(ds="5s1p", mode="A", method=method, q_err=q_err)


def job_A_essl2(method):
    sel = json.load(open(SEL)); bank = Bank("essl2"); Cn = bank.Qnom
    cyc = [c for c in RD.load_essl2() if c["cycle"] >= 14]
    R, N = len(RUNS), 15
    seeds = [[BASES[0], DS_ID["essl2"], 0, 0, lv, 0 if sg > 0 else 1] for lv, sg in RUNS]
    z0, _ = init_errors(np.full(N, cyc[0]["soc"][0]), seeds)
    f = make_filter(bank, method, R, z0, np.full((R, N), Cn), sel[method]["cfg"])
    err = []
    toff = 0.0
    for c in cyc:
        tg, Ig, Vg = prep("essl2", c["t"], c["I"], c["V"])
        cut, top = detect_events("essl2", c["t"], c["I"], c["V"], tg)
        tg = tg + toff; toff = tg[-1] + ESSL2_GAP
        ia = measured(Ig, Cn)
        if method == "accurate_zero":
            ia = zeroing(ia, Ig, tg, Cn)
        rec = []
        def on_step(k):
            if top[k]:
                rec.append(np.min(f.soc() * f.Q, axis=1))
        run_sequence(f, tg, ia, Vg, cut, top, on_step)
        Qt = c["soh"] * Cn
        for q in rec:
            err.append((np.abs(q / Qt - 1) * 100).tolist())
    return dict(ds="essl2", mode="A", method=method, pack_q_err=err)


def start_pool(items):
    """items: list of (key, t (grid)) -> eligible start positions (key, index) with 10 min + 2 h remaining."""
    pool = []
    for key, t in items:
        ok = np.where(t[-1] - t >= EXCL + MINLEN)[0]
        pool += [(key, int(i)) for i in ok]
    return pool


def b_items(ds):
    """-> list of (test id, key, grid t, I, V, z_true (N,T), Q_true (N,T), cut, top) for the (B) runs."""
    out = []
    if ds == "5s1p":
        order, tr, caps = truth_5s1p()
        for n in order:
            if not n.startswith("RW_"):
                continue
            s = tr[n]["seg"]
            tg, Ig, Vg = prep(ds, s["t"], s["I"], s["V"])
            cut, top = detect_events(ds, s["t"], s["I"], s["V"], tg)
            zt = np.stack([np.interp(tg, s["t"], z) for z in tr[n]["z"]])
            Qt = np.stack([np.interp(tg, s["t"], q) for q in tr[n]["Q"]])
            out.append((1, n, tg, Ig, Vg, zt, Qt, cut, top))
    elif ds == "elerix":
        tr, Q = truth_elerix()
        for tid, key in ((1, "SoC70_30"), (2, "WLTC")):
            s = tr[key]["seg"]
            tg, Ig, Vg = prep(ds, s["t"], s["I"], s["V"])
            cut, top = detect_events(ds, s["t"], s["I"], s["V"], tg)
            zt = np.stack([np.interp(tg, s["t"], z) for z in tr[key]["z"]])
            out.append((tid, key, tg, Ig, Vg, zt, np.full_like(zt, Q), cut, top))
    return out


def b_starts(ds):
    items = b_items(ds)
    jobs = []
    for tid in sorted({it[0] for it in items}):
        its = [it for it in items if it[0] == tid]
        pool = start_pool([(it[1], it[2]) for it in its])
        for s, base in enumerate(BASES):
            for j in range(20):
                rng = np.random.default_rng(np.random.SeedSequence([base, DS_ID[ds], tid, s * 20 + j]))
                key, i0 = pool[int(rng.integers(0, len(pool)))]
                jobs.append((ds, tid, key, i0, s, j))
    return jobs


_ITEMS = {}


def job_B(args):
    ds, tid, key, i0, s, j, method = args
    if ds not in _ITEMS:
        _ITEMS[ds] = {it[1]: it for it in b_items(ds)}
    _, _, tg, Ig, Vg, zt, Qt, cut, top = _ITEMS[ds][key]
    sel = json.load(open(SEL)); bank = Bank(ds); Cn = bank.Qnom
    i1 = int(np.searchsorted(tg, tg[i0] + EXCL + SPAN, side="right"))
    t, I, V, z, cu, to = tg[i0:i1], Ig[i0:i1], Vg[:, i0:i1], zt[:, i0:i1], cut[i0:i1], top[i0:i1]
    N = V.shape[0]; no = s * 20 + j
    seeds = [[BASES[s], DS_ID[ds], tid, no, lv, 0 if sg > 0 else 1] for lv, sg in RUNS]
    z0, Q0 = init_errors(z[:, 0], seeds, Qt[:, i0])
    ia = measured(I, Cn)
    if method == "accurate_zero":
        ia = zeroing(ia, I, t, Cn)
    f = make_filter(bank, method, len(RUNS), z0, Q0, sel[method]["cfg"])
    grid = np.arange(t[0] + EXCL, t[-1], 10.0); g = 0
    se = np.zeros(len(RUNS)); n = 0
    def on_step(k):
        nonlocal g, se, n
        while g < len(grid) and t[k] >= grid[g]:
            se += np.mean((f.soc() - z[None, :, k]) ** 2, axis=1); n += 1; g += 1
    run_sequence(f, t, ia, V, cu, to, on_step)
    return dict(ds=ds, mode="B", test=tid, key=key, i0=i0, set=s, start=j, method=method, t0=float(t[0]),
                length_h=float((t[-1] - t[0]) / 3600), soc_rmse=(np.sqrt(se / n) * 100).tolist())


def work(job):
    a = time.time()
    if job[0] == "A":
        r = job_A_5s1p(job[2]) if job[1] == "5s1p" else job_A_essl2(job[2])
    else:
        r = job_B(job[1:])
    r["sec"] = time.time() - a
    return r


def check():
    for ds in ("5s1p", "elerix"):
        items = b_items(ds)
        for it in items[:60]:
            tid, key, tg, Ig, Vg, zt, Qt, cut, top = it
            print(ds, key, f"{(tg[-1] - tg[0]) / 3600:.1f} h", "cut", int(cut.sum()), "top", int(top.sum()),
                  "z true %.3f..%.3f" % (zt.min(), zt.max()), "Q %.3f..%.3f" % (Qt.min(), Qt.max()))
        print(ds, "B starts", len(b_starts(ds)))
    cyc = [c for c in RD.load_essl2() if c["cycle"] >= 14]
    nc = nt = 0
    for c in cyc:
        tg, Ig, Vg = prep("essl2", c["t"], c["I"], c["V"])
        cu, to = detect_events("essl2", c["t"], c["I"], c["V"], tg)
        nc += cu.sum(); nt += to.sum()
    print("essl2 cycles", len(cyc), "cut events", nc, "top events", nt)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(); sys.exit()
    dss = sys.argv[2:] or ["5s1p", "elerix", "essl2"]
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "rows.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["ds"], r["mode"], r.get("test"), r.get("set"), r.get("start"), r["method"]))
    jobs = []
    for ds in dss:
        if ds in ("5s1p", "essl2"):
            jobs += [("A", ds, m) for m in METHODS if (ds, "A", None, None, None, m) not in done]
        if ds in ("5s1p", "elerix"):
            for (d, tid, key, i0, s, j) in b_starts(ds):
                jobs += [("B", d, tid, key, i0, s, j, m) for m in METHODS if (d, "B", tid, s, j, m) not in done]
    jobs.sort(key=lambda j: 0 if j[0] == "A" else 1)
    print(f"real eval: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "22")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 50 == 0 or i == len(jobs) or r["mode"] == "A":
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s last {r['ds']} {r['mode']} {r['method']} {r['sec']:.0f}s", flush=True)
