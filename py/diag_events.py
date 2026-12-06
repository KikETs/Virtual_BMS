"""POST-HOC diagnostics after the failed virtual verdict (supplement 18). Tuning packs only (54), never test packs.
Question: do end events add nothing because the information is redundant with the per-cell voltages (concept),
or because the filter gives them almost no weight (implementation)?
One random start per tuning pack (seed SeedSequence([20261206, condition index, 0])), window 10 min + 24 h,
all 10 error runs, final settings (selected_r2.json).

Variants (events are applied outside JointEKF.step, which is identical to the internal event block at the end of
step(); checked by 'proposed_ext' == 'proposed'):
  accurate, abl_common, proposed, common_model, tang, abl_events, accurate_zero   final methods (calibration)
  proposed_ext   proposed with the events applied by this script (must equal proposed)
  acc_evt        accurate model + realistic events (z_cut / z_top pseudo-measurements), accurate settings
  acc_orc        accurate + ideal events: pseudo-measurement = true SOC of the limiting cell, SD 0.005
  acc_orc_inf    acc_orc, and the claimed SOC variance of that cell is raised to at least 0.05^2 before the update
  com_orc        common states only (abl_common settings) + ideal events
  com_orc_inf    com_orc with the same variance raise
  acc_orc_all    upper-bound reference (not physically available): ideal pseudo-measurement on every cell at each event
Per variant and run: SOC RMSE (%), end capacity error (%), calibration = actual RMS SOC error / RMS claimed SD
(60 s grid). Per event: claimed SD of the limiting cell before the update, its |error| before and after, mean |error|
of all cells before and after. Per window: number of events, share of time with true SOC < 0.10 or > 0.95.
Usage: python diag_events.py [limit]  -> results\\diag_events\\raw.jsonl
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as ET

OUT = r"D:\VirtualBMS\results\diag_events"
BASE = 20261206
FINAL = ["accurate", "abl_common", "proposed", "common_model", "tang", "abl_events", "accurate_zero"]
# variant -> (method for make_filter, settings key, event mode, variance raise)
EXTRA = dict(proposed_ext=("proposed", "proposed", "real", False),
             acc_evt=("accurate", "accurate", "real", False),
             acc_orc=("accurate", "accurate", "ideal", False),
             acc_orc_inf=("accurate", "accurate", "ideal", True),
             com_orc=("abl_common", "abl_common", "ideal", False),
             com_orc_inf=("abl_common", "abl_common", "ideal", True),
             acc_orc_all=("accurate", "accurate", "ideal_all", False))
SIG_IDEAL, FLOOR = 0.005, 0.05


def raise_var(f, r, j, v):
    if f.common:
        f.P[r, j, j] = np.maximum(f.P[r, j, j], v)
    else:
        f.Pb[r, j, 0, 0] = np.maximum(f.Pb[r, j, 0, 0], v)


def run_variant(w, bank, name, seed, sel):
    import eval_core as EC
    import eval_virtual as EV
    R = len(EV.RUNS); N = w["V"].shape[0]
    ia, ii, Vm, Ba = EC.measured(w, EV.RUNS, bank.Qnom, seed)
    if name in FINAL:
        meth, key, mode, inf = name, name, None, False
    else:
        meth, key, mode, inf = EXTRA[name]
    base = meth
    if meth == "accurate_zero":
        ia, ii = EV.offset_zeroing(ia, ii, w["phase"], w["t"]); base = "accurate"
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, base, R, z0, Q0, tune=sel[key]["cfg"])
    if mode is not None:
        f.events = False                      # events applied below
    cut, top = EC.event_flags(w)
    t, zt = w["t"], w["z"]
    tg = np.arange(t[0] + EV.EXCL, t[-1], 10.0); g = 0
    tc = np.arange(t[0] + EV.EXCL, t[-1], 60.0); c = 0
    err_sq = np.zeros(R); n_sq = 0
    E2 = np.zeros(R); S2 = np.zeros(R); nc = 0
    evts = []
    rr = np.arange(R)
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        for kind, fl in (("cut", cut[k]), ("top", top[k])):
            if not fl or dt <= 0:
                continue
            j = np.argmin(Vm[:, :, k], 1) if kind == "cut" else np.argmax(Vm[:, :, k], 1)
            e_all0 = np.abs(f.soc() - zt[None, :, k])
            sd0 = np.sqrt(f.zvar()[rr, j])
            ej0 = e_all0[rr, j]
            if mode == "real":
                f._pseudo(j, f.tn["z_" + kind], f.tn["sig_" + kind])
                if f.capupd:
                    f._capacity_measurement()
            elif mode == "ideal":
                if inf:
                    raise_var(f, rr, j, FLOOR ** 2)
                f._pseudo(j, zt[j, k], SIG_IDEAL)
            elif mode == "ideal_all":
                for jj in range(N):
                    f._pseudo(np.full(R, jj), zt[jj, k], SIG_IDEAL)
            e_all1 = np.abs(f.soc() - zt[None, :, k])
            evts.append(dict(t=float(t[k] - t[0]), kind=kind, sd=sd0.tolist(), ej0=ej0.tolist(),
                             ej1=e_all1[rr, j].tolist(), ea0=e_all0.mean(1).tolist(), ea1=e_all1.mean(1).tolist()))
        while g < len(tg) and t[k] >= tg[g]:
            err_sq += np.mean((f.soc() - zt[None, :, k]) ** 2, 1); n_sq += 1; g += 1
        while c < len(tc) and t[k] >= tc[c]:
            E2 += np.mean((f.soc() - zt[None, :, k]) ** 2, 1); S2 += np.mean(f.zvar(), 1); nc += 1; c += 1
    return dict(soc_rmse=(np.sqrt(err_sq / n_sq) * 100).tolist(),
                q_err=(np.mean(np.abs(f.Q / w["Q"][None] - 1), 1) * 100).tolist(),
                calib=np.sqrt(E2 / S2).tolist(), events=evts)


def work(job):
    path, ci, k, cond = job
    import ecm as E
    import eval_core as EC
    import eval_virtual as EV
    sel = json.load(open(ET.SEL))
    bank = E.ModelBank()
    pk = EC.load_pack(path)
    seed = int(np.random.SeedSequence([BASE, ci, k]).generate_state(1)[0])
    EV.SPAN = 24 * 3600.0
    t0 = float(EV.start_times(pk, 1, seed)[0])
    w = EV.window(pk, t0)
    m = w["t"] >= w["t"][0] + EV.EXCL
    steep = float(np.mean((w["z"][:, m] < 0.10) | (w["z"][:, m] > 0.95)))
    ncut = sum(e["kind"] == "discharge_cutoff" for e in w["events"])
    ntop = sum(e["kind"] == "charge_end" for e in w["events"])
    rows = []
    for name in FINAL + list(EXTRA):
        r = run_variant(w, bank, name, seed, sel)
        rows.append(dict(pack=os.path.basename(path), ci=ci, cond=cond, t0=t0, variant=name, steep=steep,
                         ncut=ncut, ntop=ntop, **r))
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "raw.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            done.add(json.loads(l)["pack"])
    jobs = [j for j in ET.pack_list("tune") if os.path.basename(j[0]) not in done]
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    jobs.sort(key=lambda j: -j[3]["n"])
    print(f"diag_events: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "12")), maxtasksperchild=4) as pool, open(out, "a") as fo:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
