"""Model-mismatch evaluation (supplement 41): joint estimation with a shared SOC-error structure when the estimator's
per-cell models are wrong.

Per-cell model mismatch (applied to the estimator's model only; fixed per pack):
  OCV offset  d_j ~ N(0, s_ocv)  added to the shared OCV table (cell j's table = ocv0 + d_j)
  resistance  R0d, R0c, R1, R2 x exp(s_r * N(0, 1)), one factor per cell
  levels M0 (0, 0), M1 (3 mV, 0.2), M2 (6 mV, 0.3)
  tuning packs: seed (20261240, type, pack) as in the development check; test packs: seed (20261250, pack), so pack k
  has the same model error in every pack type.
Methods (JointEKF on the mismatched per-cell models, no end events, no capacity measurement):
  indep   per-cell independent estimation (base)
  zero    indep with rest zeroing of the current
  common  common current offset/gain states (dense covariance)
  shared  common states + shared SOC-error structure in the initial covariance:
          P0_zz = p0_zc^2 * 11' + p0_zi^2 * I  (p0_zi = 0.03 fixed, p0_zc tuned)
Window, start draws, measurement errors, offset variation (const / rw), initial errors and decisions as eval_v3.
Usage: python eval_mm.py tune | select [name] | extend <round> | test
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

OUT = r"D:\VirtualBMS\results\eval_mm"
LEVELS_M = {"M0": (0.0, 0.0), "M1": (0.003, 0.2), "M2": (0.006, 0.3)}
METHODS = {"indep": (False, False, False), "zero": (False, True, False), "common": (True, False, False),
           "shared": (True, False, True)}          # (common states, rest zeroing, shared SOC-error structure)
VARIANTS = ["const", "rw"]
TUNE_BASES = [20261223, 20261226, 20261227]        # re-test 1 tuning starts (used in the development check)
TEST_BASES = [20261251, 20261252, 20261253]        # new starts for the test packs
MSEED_TUNE, MSEED_TEST = 20261240, 20261250
P0_ZI = 0.03
GRID_V, GRID_I, GRID_G = EB.GRID_V, EB.GRID_I, EB.GRID_G
GRID_ZC = [0.05, 0.10, 0.15]
LADDER = dict(EB.LADDER, p0_zc=[0.0125, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40])
E_NOM_V = 3.2


def grid(method):
    common, _, shared = METHODS[method]
    out = []
    for v, i in itertools.product(GRID_V, GRID_I):
        if shared:
            out += [dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_g=g, p0_zc=c) for g in GRID_G for c in GRID_ZC]
        elif common:
            out += [dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_g=g) for g in GRID_G]
        else:
            out.append(dict(sig_v=v, sig_iproc=i, sig_vt=0.3))
    return out


def packs(split):
    return [(os.path.join(BV.OUT, split, f"{split}_{en}_{pa}_p{k}.npz"), ci, k, en, pa)
            for ci, (en, pa) in enumerate(BV.TYPES) for k in range(1 if split == "tune" else 10)]


def mismatch(params, ocv0, N, level, seed):
    s_ocv, s_r = LEVELS_M[level]
    rng = np.random.default_rng(seed)
    d = s_ocv * rng.standard_normal(N)
    f = np.exp(s_r * rng.standard_normal(N))
    out = []
    for p, fj in zip(params, f):
        q = dict(p)
        for k in ("R0d", "R0c", "R1", "R2"):
            q[k] = p[k] * fj
        out.append(q)
    return out, np.asarray(ocv0)[None, :] + d[:, None]


def run(job, decisions=True):
    path, ci, k, s, variant, level, method, tune, split = job
    import ecm as E
    import estimators as ES
    import eval_core as EC
    import eval_virtual as EV
    import decisions as DC
    bases = TUNE_BASES if split == "tune" else TEST_BASES
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([bases[s], ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    a = int(np.searchsorted(pk["t"], t0))
    R = len(EV.RUNS); N = w["V"].shape[0]; Cn = bank.Qnom
    vseed = int(np.random.SeedSequence([bases[s], ci, k, 7]).generate_state(1)[0])
    ia, ii, Vm, Ba = EB.measured(w, Cn, seed, EB.offset_path(w["t"] - w["t"][0], variant, Cn, vseed))
    common, zero, shared = METHODS[method]
    if zero:
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    meta = pk["meta"]
    acc = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])]
    ms = [MSEED_TUNE, ci, k] if split == "tune" else [MSEED_TEST, k]
    prm, ocvN = mismatch(acc, bank.ocv0, N, level, int(np.random.SeedSequence(ms).generate_state(1)[0]))
    tab = ES.TablesN(ocvN, np.repeat(np.asarray(bank.M)[None, :], N, 0))
    f = ES.JointEKF(prm, tab, Cn, Cn, R, z0, np.zeros((R, N)), Q0, common=common, events=False, capupd=False, tune=tune)
    if shared:
        idx = np.arange(N)
        f.P[:, :N, :N] = tune["p0_zc"] ** 2
        f.P[:, idx, idx] = tune["p0_zc"] ** 2 + P0_ZI ** 2
    t = w["t"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    se = np.zeros(R); n = 0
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
        f.step(dt, ia[:, kk], ii[:, kk], Ba[:, kk], Vm[:, :, kk], flags=dict(cut=False, top=False))
        while g < len(tg) and t[kk] >= tg[g]:
            se += np.mean((f.soc() - w["z"][None, :, kk]) ** 2, axis=1); n += 1; g += 1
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
    row = dict(pack=os.path.basename(path), ci=ci, k=k, set=s, variant=variant, level=level, method=method, t0=t0,
               soc_rmse=(np.sqrt(se / n) * 100).tolist(),
               q_err=(np.mean(np.abs(f.Q / pk["Q"][None, :] - 1), axis=1) * 100).tolist())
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
        r = run(job[:-1], decisions=job[-1])
        r["sec"] = time.time() - a
        r["cfg"] = job[7]
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc()[-600:], job=str(job[:7]))


def select(name="selected.json"):
    """Per (mismatch level, method): minimum median SOC RMSE over all tried configurations (all tuning packs, starts,
    variants and current-error runs); edge relative to the tried values, as eval_v3.select."""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "tune_raw.jsonl"))]
    out = {}
    for lv in LEVELS_M:
        for m in METHODS:
            by = {}
            for r in rows:
                if r["level"] == lv and r["method"] == m:
                    by.setdefault(json.dumps(r["cfg"], sort_keys=True), []).extend(r["soc_rmse"])
            best = min(by, key=lambda c: np.median(by[c]))
            cfg = json.loads(best)
            tried = {kk: sorted({json.loads(c)[kk] for c in by}) for kk in LADDER if kk in cfg}
            edge = [kk for kk, vals in tried.items() if cfg[kk] in (vals[0], vals[-1]) and len(vals) > 1
                    and not ((cfg[kk] == vals[0] == LADDER[kk][0]) or (cfg[kk] == vals[-1] == LADDER[kk][-1]))]
            out[f"{lv}|{m}"] = dict(cfg=cfg, soc=float(np.median(by[best])), n=len(by[best]), edge=edge, tried=tried)
            print(lv, m, out[f"{lv}|{m}"])
    json.dump(out, open(os.path.join(OUT, name), "w"), indent=1)


def extend_jobs(sel):
    jobs = []
    for key, s in sel.items():
        if not s["edge"]:
            continue
        lv, m = key.split("|")
        opts = {}
        for kk, v in s["cfg"].items():
            if kk in s["edge"]:
                lad = LADDER[kk]; i = lad.index(v)
                opts[kk] = lad[max(0, i - 2):i] if v == s["tried"][kk][0] else lad[i + 1:i + 3]
            else:
                opts[kk] = [v]
        keys = sorted(opts)
        cfgs = [dict(zip(keys, c)) for c in itertools.product(*(opts[kk] for kk in keys))]
        jobs += [(p, ci, k, st, var, lv, m, cfg, "tune", False) for (p, ci, k, en, pa) in packs("tune")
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
        jobs = [(p, ci, k, s, v, lv, m, cfg, "tune", False) for (p, ci, k, en, pa) in packs("tune")
                for s in range(3) for v in VARIANTS for lv in LEVELS_M for m in METHODS for cfg in grid(m)]
        out = os.path.join(OUT, "tune_raw.jsonl")
    else:                                                       # test
        sel = json.load(open(os.path.join(OUT, "selected_r2.json")))
        jobs = [(p, ci, k, s, v, lv, m, sel[f"{lv}|{m}"]["cfg"], "test", True) for (p, ci, k, en, pa) in packs("test")
                for s in range(3) for v in VARIANTS for lv in LEVELS_M for m in METHODS]
        out = os.path.join(OUT, "test.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["pack"], r["set"], r["variant"], r["level"], r["method"], json.dumps(r["cfg"], sort_keys=True)))
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[3], j[4], j[5], j[6], json.dumps(j[7], sort_keys=True)) not in done]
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
