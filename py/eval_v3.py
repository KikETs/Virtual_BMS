"""Re-test evaluation (supplement 29): current-error handling x end-region visits x parking current x offset variation.
Treatments (base = accurate per-cell independent): none, zero (rest zeroing; acts only in phase 'rest'), common
(common offset/gain states), common_zero; secondary cm_none (common-model independent, no handling).
Offset variation (error levels 1-4 only): const, rw (random walk, 1-day SD 0.5 % C) -- as eval_b.
Decision errors (absolute):
  sop_d / sop_c: |estimate - truth| / C * 100 at evaluation times whose true value is below the cap (5 C / 2 C);
                 cap shares: sop_d_cap / sop_c_cap = share of evaluation times with a capped truth (scalar),
                 sop_d_estcap / sop_c_estcap = share of those capped times where the estimate is capped too (per run).
  soe_abs: |estimate - truth| / (N * mean Q * 3.2 V) * 100;  bal_mae, bal_mis as eval_b.
Usage: python eval_v3.py tune | select [name] | extend <round> | test | long
  long = secondary: ends 'none' test packs, one 72 h window from the pack start, SOC RMSE per 6 h bin.
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_packs_v3 as BV
import eval_b as EB

OUT = r"D:\VirtualBMS\results\eval_v3"
TREAT = {"none": ("accurate", False), "zero": ("accurate", True), "common": ("abl_common", False),
         "common_zero": ("abl_common", True), "cm_none": ("common_model", False)}
VARIANTS = ["const", "rw"]
TEST_BASES = [20261222, 20261224, 20261225]
TUNE_BASES = [20261223, 20261226, 20261227]
GRID_V, GRID_I, GRID_G = EB.GRID_V, EB.GRID_I, EB.GRID_G
LADDER = EB.LADDER
E_NOM_V = 3.2
LONG_SPAN, LONG_BIN = 72 * 3600.0, 6 * 3600.0


def grid(treat):
    base = TREAT[treat][0]
    out = []
    for v, i in itertools.product(GRID_V, GRID_I):
        if base == "abl_common":
            out += [dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_g=g) for g in GRID_G]
        else:
            out.append(dict(sig_v=v, sig_iproc=i, sig_vt=0.3))
    return out


def packs(split, ends=None):
    out = []
    for ci, (en, pa) in enumerate(BV.TYPES):
        if ends is not None and en != ends:
            continue
        for k in range(1 if split == "tune" else 10):
            out.append((os.path.join(BV.OUT, split, f"{split}_{en}_{pa}_p{k}.npz"), ci, k, en, pa))
    return out


def run(job, decisions=True, long=False):
    path, ci, k, s, variant, method, tune, bases = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    import decisions as DC
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
    if long:
        EV.SPAN = LONG_SPAN
        t0 = float(pk["t"][0])
    else:
        EV.SPAN = 24 * 3600.0
        t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    a = int(np.searchsorted(pk["t"], t0))
    R = len(EV.RUNS); N = w["V"].shape[0]; Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
    var_path = EB.offset_path(w["t"] - w["t"][0], variant, Cn, vseed)
    ia, ii, Vm, Ba = EB.measured(w, Cn, seed, var_path)
    base, zero = TREAT[method]
    if zero:
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, base, R, z0, Q0, tune=tune)
    cut, top = EC.event_flags(w)
    t = w["t"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(R); n = 0
    nb = int(np.ceil(LONG_SPAN / LONG_BIN)); seb = np.zeros((nb, R)); nbin = np.zeros(nb)
    keys = ("sop_d", "sop_c", "sop_d_estcap", "sop_c_estcap", "soe_abs", "bal_mae", "bal_mis")
    dec = {kk: [] for kk in keys}
    ncap = {"sop_d": 0, "sop_c": 0}; nsop = 0
    if decisions:
        dd = np.load(path[:-4] + "_dec.npz")
        sop_at = {int(i) - a: j for j, i in enumerate(dd["sop_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
        soe_at = {int(i) - a: j for j, i in enumerate(dd["soe_idx"]) if a <= i < a + len(t) and pk["t"][i] >= t[0] + EV.EXCL}
        Cref = float(np.mean(pk["Q"]))
        Enom = N * Cref * E_NOM_V
    for kk in range(len(t)):
        dt = t[kk] - t[kk - 1] if kk else 0.0
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=cut[kk], top=top[kk]))
        while g < len(tg) and t[kk] >= tg[g]:
            e2 = np.mean((f.soc() - w["z"][None, :, kk]) ** 2, axis=1)
            se += e2; n += 1
            b = min(int((tg[g] - t[0]) // LONG_BIN), nb - 1); seb[b] += e2; nbin[b] += 1
            g += 1
        if decisions and (kk in sop_at or kk in soe_at):
            st = DC.state(f)
            if kk in sop_at:
                j = sop_at[kk]; nsop += 1
                sd, sc = DC.sop(st, Cref)
                for key, est, tru, cap in (("sop_d", sd, dd["sop_dis"][j], 5.0), ("sop_c", sc, dd["sop_chg"][j], 2.0)):
                    if tru >= cap * Cref * (1 - 1e-9):
                        ncap[key] += 1
                        dec[key + "_estcap"].append((est >= cap * Cref * (1 - 1e-6)).astype(float) * 100)
                    else:
                        dec[key].append(np.abs(est - tru) / Cref * 100)
                bt = DC.balancing(w["z"][:, kk], pk["Q"])
                be = DC.balancing(st["z"], st["Q"])
                dec["bal_mae"].append(np.mean(np.abs(be - bt[None]), axis=1) / Cn * 100)
                dec["bal_mis"].append(np.mean((be > 0.005 * Cn) != (bt[None] > 0.005 * Cn), axis=1) * 100)
            if kk in soe_at:
                j = soe_at[kk]
                e = DC.soe(st, 0.5 * Cref)
                dec["soe_abs"].append(np.abs(e - dd["soe"][j]) / Enom * 100)
    row = dict(pack=os.path.basename(path), ci=ci, k=k, set=s, variant=variant, method=method, t0=t0,
               soc_rmse=(np.sqrt(se / n) * 100).tolist())
    if long:
        row["bin_rmse"] = [(np.sqrt(seb[b] / nbin[b]) * 100).tolist() if nbin[b] else None for b in range(nb)]
    for key, v in dec.items():
        row[key] = np.mean(v, axis=0).tolist() if v else None
        row["n_" + key] = len(v)
    if decisions:
        row["sop_d_cap"] = ncap["sop_d"] / max(nsop, 1) * 100
        row["sop_c_cap"] = ncap["sop_c"] / max(nsop, 1) * 100
    return row


def work(job):
    a = time.time()
    try:
        r = run(job[:-2], decisions=job[-2], long=job[-1])
        r["sec"] = time.time() - a
        r["cfg"] = job[6]
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-600:], job=str(job[:6]))


def select(name="selected.json"):
    """As eval_b.select (minimum median SOC RMSE over all tried configurations; edge relative to the tried values)."""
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
        jobs += [(p, ci, k, st, var, m, cfg, TUNE_BASES, False, False) for (p, ci, k, en, pa) in packs("tune")
                 for st in range(3) for var in VARIANTS for cfg in cfgs]
    return jobs


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "select":
        select(sys.argv[2] if len(sys.argv) > 2 else "selected.json"); sys.exit()
    if mode == "extend":
        rd = int(sys.argv[2])
        sel = json.load(open(os.path.join(OUT, "selected.json" if rd == 1 else f"selected_r{rd - 1}.json")))
        jobs = extend_jobs(sel); out = os.path.join(OUT, "tune_raw.jsonl"); sys.argv = sys.argv[:2]
    elif mode == "tune":
        jobs = [(p, ci, k, s, v, m, cfg, TUNE_BASES, False, False) for (p, ci, k, en, pa) in packs("tune")
                for s in range(3) for v in VARIANTS for m in TREAT for cfg in grid(m)]
        out = os.path.join(OUT, "tune_raw.jsonl")
    else:
        sel = json.load(open(os.path.join(OUT, "selected_r2.json")))
        if mode == "test":
            jobs = [(p, ci, k, s, v, m, sel[m]["cfg"], TEST_BASES, True, False) for (p, ci, k, en, pa) in packs("test")
                    for s in range(3) for v in VARIANTS for m in TREAT]
            out = os.path.join(OUT, "test.jsonl")
        else:                                                   # long
            jobs = [(p, ci, k, 0, v, m, sel[m]["cfg"], TEST_BASES, False, True) for (p, ci, k, en, pa) in packs("test", "none")
                    for v in VARIANTS for m in TREAT]
            out = os.path.join(OUT, "long.jsonl")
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
