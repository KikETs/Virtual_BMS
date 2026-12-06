"""POST-HOC addendum to diag_events.py (supplement 19). The upper-bound reference in supplement 18 (ideal
pseudo-measurement on every cell at each event) was weakened by the over-confident SOC variance (claimed SD ~0.1 %),
so it is repeated with the variance of every cell raised to at least 0.05^2 before the update. Same packs, starts,
seeds and settings; also records the RMSE of the limiting cells in the hour after each event (persistence).
Usage: python diag_events2.py  -> results\\diag_events\\raw2.jsonl
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_events as DE
import eval_test as ET

VARIANTS = ["accurate", "acc_orc_all_inf", "com_orc_all_inf"]


def run(w, bank, name, seed, sel):
    import eval_core as EC
    import eval_virtual as EV
    R = len(EV.RUNS); N = w["V"].shape[0]
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, bank.Qnom, seed)
    key = "abl_common" if name.startswith("com") else "accurate"
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, key, R, z0, Q0, tune=sel[key]["cfg"])
    cut, top = EC.event_flags(w)
    t, zt = w["t"], w["z"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    err_sq = np.zeros(R); n_sq = 0
    after = []                                   # (k_event, j per run) for persistence
    rr = np.arange(R)
    hour_err = []
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        for kind, fl in (("cut", cut[k]), ("top", top[k])):
            if not fl or dt <= 0:
                continue
            j = np.argmin(Vm[:, :, k], 1) if kind == "cut" else np.argmax(Vm[:, :, k], 1)
            if name != "accurate":
                for jj in range(N):
                    DE.raise_var(f, rr, np.full(R, jj), DE.FLOOR ** 2)
                    f._pseudo(np.full(R, jj), zt[jj, k], DE.SIG_IDEAL)
            after.append(dict(t=t[k], j=j, kind=kind, e=[], ea=[]))
        for a in after:
            if t[k] - a["t"] <= 3600.0 and (not a["e"] or t[k] - a.get("last", -1e9) >= 60.0):
                a["e"].append(np.abs(f.soc()[rr, a["j"]] - zt[a["j"], k])); a["last"] = t[k]
                a["ea"].append(np.abs(f.soc() - zt[None, :, k]).mean(1))
        while g < len(tg) and t[k] >= tg[g]:
            err_sq += np.mean((f.soc() - zt[None, :, k]) ** 2, 1); n_sq += 1; g += 1
    ev = [dict(kind=a["kind"], e0=a["e"][0].tolist(), e1h=np.mean(a["e"], 0).tolist(),
               ea0=a["ea"][0].tolist(), ea1h=np.mean(a["ea"], 0).tolist()) for a in after]
    return dict(soc_rmse=(np.sqrt(err_sq / n_sq) * 100).tolist(), events=ev)


def work(job):
    path, ci, k, cond = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    sel = json.load(open(ET.SEL))
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([DE.BASE, ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    return [dict(pack=os.path.basename(path), ci=ci, cond=cond, variant=v, **run(w, bank, v, seed, sel))
            for v in VARIANTS]


if __name__ == "__main__":
    out = os.path.join(DE.OUT, "raw2.jsonl")
    jobs = list(ET.pack_list("tune"))
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    jobs.sort(key=lambda j: -j[3]["n"])
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "12")), maxtasksperchild=4) as pool, open(out, "w") as fo:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
