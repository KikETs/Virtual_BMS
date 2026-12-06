"""Model-mismatch evaluation 2 (supplement 44): the shared SOC-error structure with a shared current noise.
New method 'shared_cpn' = common current offset/gain states + initial SOC covariance p0_zc^2 11' + 0.03^2 I
(p0_zc = 0.05 fixed) + correlated process noise from the shared current measurement:
    Q_zz += (sig_ic * Cn * dt / 3600)^2 u u',  u_j = 1 / Q_j   (diagonal sig_iproc stays as the per-cell part)
Model mismatch, methods indep / zero / common / shared, window, errors and decisions as eval_mm (supplement 41).
Tuning: re-test 1 tuning packs, starts and mismatch seeds as eval_mm; only shared_cpn is tuned here, the other four
methods keep their eval_mm settings (results\\eval_mm\\selected_r2.json, same tuning jobs).
Test: NEW test packs (results\\packs_v5\\test, seed base 20261260), starts 20261261-63, mismatch seed (20261270, pack).
Usage: python eval_mm2.py tune | select [name] | extend <round> | test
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
import eval_mm as MM

OUT = r"D:\VirtualBMS\results\eval_mm2"
PACKS_TEST = r"D:\VirtualBMS\results\packs_v5\test"
SEL_OLD = r"D:\VirtualBMS\results\eval_mm\selected_r2.json"
METHODS = ["indep", "zero", "common", "shared", "shared_cpn"]
TEST_BASES = [20261261, 20261262, 20261263]
MSEED_TEST = 20261270
P0_ZC = 0.05
LADDER = dict(MM.LADDER, sig_ic=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0])


def grid():
    return [dict(sig_v=v, sig_iproc=i, sig_vt=0.3, p0_g=g, p0_zc=P0_ZC, sig_ic=c)
            for v, i, g, c in itertools.product(MM.GRID_V, MM.GRID_I, MM.GRID_G, (0.2, 0.5, 1.0, 2.0))]


def packs(split):
    if split == "tune":
        return MM.packs("tune")
    return [(os.path.join(PACKS_TEST, f"test_{en}_{pa}_p{k}.npz"), ci, k, en, pa)
            for ci, (en, pa) in enumerate(BV.TYPES) for k in range(10)]


def make_class():
    import estimators as ES

    class CorrEKF(ES.JointEKF):
        sig_ic = 0.0

        def step(self, dt, ia, ii, B, Vm, flags=None):
            if dt > 0 and self.sig_ic > 0:
                N = self.N
                u = self.Cn * dt / (3600.0 * self.Q)
                self.P[:, :N, :N] += self.sig_ic ** 2 * u[:, :, None] * u[:, None, :]
            super().step(dt, ia, ii, B, Vm, flags)
    return CorrEKF


def run(job, decisions=True):
    path, ci, k, s, variant, level, method, tune, split = job
    import ecm as E
    import estimators as ES
    import eval_core as EC
    import eval_virtual as EV
    import decisions as DC
    bases = MM.TUNE_BASES if split == "tune" else TEST_BASES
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
    if method == "zero":
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"])
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    meta = pk["meta"]
    acc = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])]
    ms = [MM.MSEED_TUNE, ci, k] if split == "tune" else [MSEED_TEST, k]
    prm, ocvN = MM.mismatch(acc, bank.ocv0, N, level, int(np.random.SeedSequence(ms).generate_state(1)[0]))
    tab = ES.TablesN(ocvN, np.repeat(np.asarray(bank.M)[None, :], N, 0))
    f = make_class()(prm, tab, Cn, Cn, R, z0, np.zeros((R, N)), Q0, common=method in ("common", "shared", "shared_cpn"),
                     events=False, capupd=False, tune=tune)
    f.sig_ic = tune.get("sig_ic", 0.0) if method == "shared_cpn" else 0.0
    if method in ("shared", "shared_cpn"):
        idx = np.arange(N)
        f.P[:, :N, :N] = tune["p0_zc"] ** 2
        f.P[:, idx, idx] = tune["p0_zc"] ** 2 + MM.P0_ZI ** 2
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
        Enom = N * Cref * MM.E_NOM_V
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
    """shared_cpn per mismatch level: minimum median SOC RMSE over all tried configurations (as eval_mm.select);
    the other four methods are copied from eval_mm's selection."""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "tune_raw.jsonl"))]
    out = {k: v for k, v in json.load(open(SEL_OLD)).items() if k.split("|")[1] in METHODS}
    for lv in MM.LEVELS_M:
        by = {}
        for r in rows:
            if r["level"] == lv:
                by.setdefault(json.dumps(r["cfg"], sort_keys=True), []).extend(r["soc_rmse"])
        best = min(by, key=lambda c: np.median(by[c]))
        cfg = json.loads(best)
        tried = {kk: sorted({json.loads(c)[kk] for c in by}) for kk in LADDER if kk in cfg}
        edge = [kk for kk, vals in tried.items() if cfg[kk] in (vals[0], vals[-1]) and len(vals) > 1
                and not ((cfg[kk] == vals[0] == LADDER[kk][0]) or (cfg[kk] == vals[-1] == LADDER[kk][-1]))]
        out[f"{lv}|shared_cpn"] = dict(cfg=cfg, soc=float(np.median(by[best])), n=len(by[best]), edge=edge, tried=tried)
        print(lv, "shared_cpn", out[f"{lv}|shared_cpn"])
    json.dump(out, open(os.path.join(OUT, name), "w"), indent=1)


def extend_jobs(sel):
    jobs = []
    for lv in MM.LEVELS_M:
        s = sel[f"{lv}|shared_cpn"]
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
        jobs += [(p, ci, k, st, var, lv, "shared_cpn", cfg, "tune", False) for (p, ci, k, en, pa) in packs("tune")
                 for st in range(3) for var in MM.VARIANTS for cfg in cfgs]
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
        jobs = [(p, ci, k, s, v, lv, "shared_cpn", cfg, "tune", False) for (p, ci, k, en, pa) in packs("tune")
                for s in range(3) for v in MM.VARIANTS for lv in MM.LEVELS_M for cfg in grid()]
        out = os.path.join(OUT, "tune_raw.jsonl")
    else:                                                       # test
        sel = json.load(open(os.path.join(OUT, "selected_r2.json")))
        jobs = [(p, ci, k, s, v, lv, m, sel[f"{lv}|{m}"]["cfg"], "test", True) for (p, ci, k, en, pa) in packs("test")
                for s in range(3) for v in MM.VARIANTS for lv in MM.LEVELS_M for m in METHODS]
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
    with Pool(int(os.environ.get("NWORK", "10")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)
