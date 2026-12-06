"""Post-hoc sensitivity runs for the re-test (after the registered verdict; results go to results\\eval_v3\\posthoc).
  common_r0 : test + long with the pre-extension selection of common / common_zero (selected.json, round 0)
              -> does the late 72 h growth disappear, and do H1-H4 change?
  base_tune : tuning of none / cm_none below the registered ladder floor (sig_v 0.0025-0.01, sig_iproc 0.005-0.02)
  base_test : test + long of none / cm_none with the new minimum-median settings (only if they changed)
  verdict   : verdict_v3 on test.jsonl with the replaced rows (written to posthoc\\<name>\\verdict.md)
Usage: python posthoc_v3.py common_r0 | base_tune | base_select | base_test | verdict <name>"""
import itertools, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import eval_v3 as V

PH = os.path.join(V.OUT, "posthoc"); os.makedirs(PH, exist_ok=True)


def run_jobs(jobs, out):
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["pack"], r["set"], r["variant"], r["method"], json.dumps(r["cfg"], sort_keys=True), "bin_rmse" in r))
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[3], j[4], j[5], json.dumps(j[6], sort_keys=True), j[9]) not in done]
    print(f"{os.path.basename(out)}: {len(jobs)} jobs", flush=True)
    t0 = time.time(); nerr = 0
    with Pool(int(os.environ.get("NWORK", "22")), maxtasksperchild=20) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(V.work, jobs), 1):
            if "error" in r:
                nerr += 1; print("ERROR", r["job"], r["error"], flush=True); continue
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s errors {nerr}", flush=True)


def test_long_jobs(cfgs):
    jt = [(p, ci, k, s, v, m, cfgs[m], V.TEST_BASES, True, False) for (p, ci, k, en, pa) in V.packs("test")
          for s in range(3) for v in V.VARIANTS for m in cfgs]
    jl = [(p, ci, k, 0, v, m, cfgs[m], V.TEST_BASES, False, True) for (p, ci, k, en, pa) in V.packs("test", "none")
          for v in V.VARIANTS for m in cfgs]
    return jt, jl


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "common_r0":
        s0 = json.load(open(os.path.join(V.OUT, "selected.json")))
        cfgs = {m: s0[m]["cfg"] for m in ("common", "common_zero")}
        print(cfgs)
        jt, jl = test_long_jobs(cfgs)
        d = os.path.join(PH, "common_r0"); os.makedirs(d, exist_ok=True)
        run_jobs(jt, os.path.join(d, "test_rows.jsonl")); run_jobs(jl, os.path.join(d, "long_rows.jsonl"))
    elif mode == "base_tune":
        cfgs = [dict(sig_v=v, sig_iproc=i, sig_vt=0.3) for v, i in itertools.product((0.0025, 0.005, 0.01), (0.005, 0.01, 0.02))
                if not (v == 0.01 and i == 0.02)]
        jobs = [(p, ci, k, s, var, m, c, V.TUNE_BASES, False, False) for (p, ci, k, en, pa) in V.packs("tune")
                for s in range(3) for var in V.VARIANTS for m in ("none", "cm_none") for c in cfgs]
        run_jobs(jobs, os.path.join(PH, "base_tune.jsonl"))
    elif mode == "base_select":
        rows = [json.loads(l) for l in open(os.path.join(V.OUT, "tune_raw.jsonl"))]
        rows += [json.loads(l) for l in open(os.path.join(PH, "base_tune.jsonl"))]
        out = {}
        for m in ("none", "cm_none"):
            by = {}
            for r in rows:
                if r.get("method") == m:
                    by.setdefault(json.dumps(r["cfg"], sort_keys=True), []).extend(r["soc_rmse"])
            ranked = sorted(by, key=lambda c: np.median(by[c]))
            for c in ranked[:5]:
                print(m, c, f"median {np.median(by[c]):.3f} n {len(by[c])}")
            out[m] = dict(cfg=json.loads(ranked[0]), soc=float(np.median(by[ranked[0]])))
        json.dump(out, open(os.path.join(PH, "base_selected.json"), "w"), indent=1)
    elif mode == "base_test":
        sel = json.load(open(os.path.join(PH, "base_selected.json")))
        cfgs = {m: sel[m]["cfg"] for m in sel}
        d = os.path.join(PH, "base"); os.makedirs(d, exist_ok=True)
        jt, jl = test_long_jobs(cfgs)
        run_jobs(jt, os.path.join(d, "test_rows.jsonl")); run_jobs(jl, os.path.join(d, "long_rows.jsonl"))
    elif mode == "verdict":
        name = sys.argv[2]; d = os.path.join(PH, name)
        for kind in ("test", "long"):
            new = [json.loads(l) for l in open(os.path.join(d, f"{kind}_rows.jsonl"))]
            ms = {r["method"] for r in new}
            old = [json.loads(l) for l in open(os.path.join(V.OUT, f"{kind}.jsonl"))]
            with open(os.path.join(d, f"{kind}.jsonl"), "w") as fo:
                for r in [r for r in old if r["method"] not in ms] + new:
                    fo.write(json.dumps(r) + "\n")
        import verdict_v3 as VV
        VV.D = d
        sys.argv = ["verdict_v3.py", os.path.join(d, "test.jsonl"), os.path.join(d, "long.jsonl")]
        VV.main()
