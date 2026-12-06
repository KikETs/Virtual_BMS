"""Part B evaluation (supplement 25): current-error handling x rest type x load x offset variation, plus BMS decisions.
Treatments (base = accurate per-cell independent):  none, zero (rest zeroing), topreset (full-charge reset),
common (common offset/gain states), common_zero (rest zeroing + common states); secondary: cm_none (common-model
independent, no handling). Part A extras on (daily rest, constant offset): the registered methods meandiff, tang,
proposed, abl_events with their registered settings (selected_r2.json).
Offset variation (added to the measured current of error levels 1-4; level 0 stays error free):
  const: none; sine: 0.5 % C * sin(2 pi t / 1 day + phi); rw: random walk with a 1-day SD of 0.5 % C.
Usage: python eval_b.py tune            -> results\\eval_b\\tune_raw.jsonl (grid on the 6 tuning packs, SOC only)
       python eval_b.py select          -> results\\eval_b\\selected.json
       python eval_b.py test            -> results\\eval_b\\test.jsonl (SOC + decisions)
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_b as BB

OUT = r"D:\VirtualBMS\results\eval_b"
SEL_R2 = r"D:\VirtualBMS\results\tuning3\selected_r2.json"
TREAT = {"none": ("accurate", False, False), "zero": ("accurate", True, False), "topreset": ("accurate", False, True),
         "common": ("abl_common", False, False), "common_zero": ("abl_common", True, False),
         "cm_none": ("common_model", False, False)}
POSTHOC = {"topreset_lim": ("accurate", False, "limit")}     # supplement 28: reset only the highest-voltage cell
E_NOM_V = 3.2                                                # LFP nominal cell voltage for the SOE reference energy
PART_A = ["meandiff", "tang", "proposed", "abl_events"]
VARIANTS = ["const", "sine", "rw"]
TEST_BASES = [20261212, 20261214, 20261215]
TUNE_BASES = [20261213, 20261216, 20261217]
GRID_V, GRID_I, GRID_G = [0.01, 0.02, 0.05, 0.1, 0.2], [0.02, 0.2, 0.5], [0.005, 0.02]


def grid(treat):
    base = TREAT[treat][0]
    out = []
    for v, i in itertools.product(GRID_V, GRID_I):
        if base == "abl_common":
            out += [dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_g=g) for g in GRID_G]
        else:
            out.append(dict(sig_v=v, sig_iproc=i, sig_vt=0.3))
    return out


def packs(split):
    out = []
    for ci, (ld, rt) in enumerate(BB.TYPES):
        for k in range(1 if split == "tune" else 10):
            out.append((os.path.join(BB.OUT, split, f"{split}_{ld}_{rt}_p{k}.npz"), ci, k, ld, rt))
    return out


def offset_path(t, variant, C, seed):
    if variant == "const":
        return np.zeros(len(t))
    rng = np.random.default_rng(seed)
    if variant == "sine":
        return 0.005 * C * np.sin(2 * np.pi * t / 86400.0 + rng.uniform(0, 2 * np.pi))
    dt = np.r_[0.0, np.diff(t)]
    return np.cumsum(rng.standard_normal(len(t)) * 0.005 * C * np.sqrt(dt / 86400.0))


def measured(w, Cnom, seed, var_path):
    """As eval_core.measured, with a time-varying offset added in error levels 1-4."""
    import eval_core as EC
    import eval_virtual as EV
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, Cnom, seed)
    for r, (lv, sg) in enumerate(EV.RUNS):
        if lv > 0:
            ia[r] += var_path; ii[r] += var_path
    return ia, ii, Vm, Ba


def make(w, bank, method, R, z0, Q0, tune, topreset):
    import eval_core as EC
    f = EC.make_filter(w, bank, method, R, z0, Q0, tune=tune)
    if topreset:
        f.topreset = topreset
    return f


def run(job, decisions=True):
    path, ci, k, s, variant, method, tune, bases = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    import decisions as DC
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    a = int(np.searchsorted(pk["t"], t0))
    R = len(EV.RUNS); N = w["V"].shape[0]; Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
    var_path = offset_path(w["t"] - w["t"][0], variant, Cn, vseed)
    ia, ii, Vm, Ba = measured(w, Cn, seed, var_path)
    if method in TREAT or method in POSTHOC:
        base, zero, topr = {**TREAT, **POSTHOC}[method]
    else:
        base, zero, topr = method, False, False
    if zero:
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = make(w, bank, base, R, z0, Q0, tune, topr)
    cut, top = EC.event_flags(w)
    t = w["t"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(R); n = 0
    dec = {"sop_d": [], "sop_c": [], "soe": [], "soe_abs": [], "bal_mae": [], "bal_mis": []}
    if decisions:
        dd = np.load(path[:-4] + "_dec.npz")
        sop_at = {int(i) - a: j for j, i in enumerate(dd["sop_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
        soe_at = {int(i) - a: j for j, i in enumerate(dd["soe_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
        Cref = float(np.mean(pk["Q"]))
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
        while g < len(tg) and t[kk] >= tg[g]:
            se += np.mean((f.soc() - w["z"][None, :, kk]) ** 2, axis=1); n += 1; g += 1
        if decisions and (kk in sop_at or kk in soe_at):
            st = DC.state(f)
            if kk in sop_at:
                j = sop_at[kk]
                sd, sc = DC.sop(st, Cref)
                dec["sop_d"].append(np.abs(sd / dd["sop_dis"][j] - 1) * 100)
                dec["sop_c"].append(np.abs(sc / max(dd["sop_chg"][j], 1e-9) - 1) * 100 if dd["sop_chg"][j] > 0 else np.abs(sc) / Cref * 100)
                bt = DC.balancing(w["z"][:, kk], pk["Q"])
                be = DC.balancing(st["z"], st["Q"])
                dec["bal_mae"].append(np.mean(np.abs(be - bt[None]), axis=1) / Cn * 100)
                dec["bal_mis"].append(np.mean((be > 0.005 * Cn) != (bt[None] > 0.005 * Cn), axis=1) * 100)
            if kk in soe_at:
                j = soe_at[kk]
                e = DC.soe(st, 0.5 * Cref)
                Enom = N * Cref * E_NOM_V                          # nominal pack energy (Wh)
                # supplement 28 (post hoc): true SOE 0 -> |estimate| / nominal energy; absolute error added
                dec["soe"].append(np.abs(e / dd["soe"][j] - 1) * 100 if dd["soe"][j] > 0 else np.abs(e) / Enom * 100)
                dec["soe_abs"].append(np.abs(e - dd["soe"][j]) / Enom * 100)
    row = dict(pack=os.path.basename(path), ci=ci, k=k, set=s, variant=variant, method=method, t0=t0,
               soc_rmse=(np.sqrt(se / n) * 100).tolist())
    for key, v in dec.items():
        row[key] = np.mean(v, axis=0).tolist() if v else None
        row["n_" + key] = len(v)
    return row


def work(job):
    a = time.time()
    try:
        r = run(job[:-1], decisions=job[-1])
        r["sec"] = time.time() - a
        r["cfg"] = job[6]
        return r
    except Exception as e:
        import traceback
        return dict(error=traceback.format_exc()[-600:], job=str(job[:6]))


# edge extension (supplement 14 rule): ladders as registered there
LADDER = {"sig_v": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6], "sig_iproc": [0.02, 0.2, 0.5, 1, 2, 4, 8],
          "p0_g": [0.0003, 0.0006, 0.00125, 0.0025, 0.005, 0.02, 0.04, 0.08, 0.16, 0.32]}


def select(name="selected.json"):
    """Minimum median SOC RMSE over all configurations tried for the method (first tried wins ties, file order);
    edge = selected value is the smallest or largest value tried for that key (and not the ladder end)."""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "tune_raw.jsonl"))]
    out = {}
    for m in TREAT:
        by = {}
        for r in rows:
            if r.get("method") == m:
                by.setdefault(json.dumps(r["cfg"], sort_keys=True), []).extend(r["soc_rmse"])
        best = min(by, key=lambda c: np.median(by[c]))
        cfg = json.loads(best)
        tried = {kk: sorted({json.loads(c)[kk] for c in by}) for kk in LADDER if kk in cfg}
        edge = [kk for kk, vals in tried.items() if cfg[kk] in (vals[0], vals[-1]) and len(vals) > 1
                and not ((cfg[kk] == vals[0] == LADDER[kk][0]) or (cfg[kk] == vals[-1] == LADDER[kk][-1]))]
        out[m] = dict(cfg=cfg, soc=float(np.median(by[best])), n=len(by[best]), edge=edge, tried=tried)
        print(m, out[m])
    json.dump(out, open(os.path.join(OUT, name), "w"), indent=1)


def extend_jobs(sel):
    """New configurations: for each edge key, two ladder values beyond the edge; other keys fixed at the selection."""
    jobs = []
    for m, s in sel.items():
        if not s["edge"]:
            continue
        opts = {}
        for kk, v in s["cfg"].items():
            if kk in s["edge"]:
                lad = LADDER[kk]; i = lad.index(v)
                opts[kk] = lad[max(0, i - 2):i] if v == s["tried"][kk][0] else lad[i + 1:i + 3]
            else:
                opts[kk] = [v]
        keys = sorted(opts)
        cfgs = [dict(zip(keys, c)) for c in itertools.product(*(opts[kk] for kk in keys))]
        jobs += [(p, ci, k, st, var, m, cfg, TUNE_BASES, False) for (p, ci, k, ld, rt) in packs("tune")
                 for st in range(3) for var in VARIANTS for cfg in cfgs]
    return jobs


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "select":
        select(sys.argv[2] if len(sys.argv) > 2 else "selected.json"); sys.exit()
    if mode == "extend":                       # python eval_b.py extend <round>: reads selected[_r<round-1>].json
        rd = int(sys.argv[2])
        sel = json.load(open(os.path.join(OUT, "selected.json" if rd == 1 else f"selected_r{rd - 1}.json")))
        jobs = extend_jobs(sel)
        out = os.path.join(OUT, "tune_raw.jsonl")
        sys.argv = sys.argv[:2]
    elif mode == "tune":
        jobs = [(p, ci, k, s, v, m, cfg, TUNE_BASES, False) for (p, ci, k, ld, rt) in packs("tune") for s in range(3)
                for v in VARIANTS for m in TREAT for cfg in grid(m)]
        out = os.path.join(OUT, "tune_raw.jsonl")
    else:
        sel = json.load(open(os.path.join(OUT, "selected_r2.json")))      # final selection after edge extension
        r2 = json.load(open(SEL_R2))
        jobs = []
        for (p, ci, k, ld, rt) in packs("test"):
            for s in range(3):
                for v in VARIANTS:
                    jobs += [(p, ci, k, s, v, m, sel[m]["cfg"], TEST_BASES, True) for m in TREAT]
                    jobs += [(p, ci, k, s, v, m, sel["topreset"]["cfg"], TEST_BASES, True) for m in POSTHOC]
                    if rt == "daily" and v == "const":
                        jobs += [(p, ci, k, s, v, m, r2[m]["cfg"], TEST_BASES, True) for m in PART_A]
        out = os.path.join(OUT, "test.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["pack"], r["set"], r["variant"], r["method"], json.dumps(r["cfg"], sort_keys=True)))
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[3], j[4], j[5], json.dumps(j[6], sort_keys=True)) not in done]
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    print(f"{mode}: {len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "22")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)
