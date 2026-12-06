"""Virtual-pack evaluation windows (random starts) and the rest-time offset zeroing comparison.

A window starts at t0 (random, from the start seed sets), runs 10 min + 24 h, and all ten current-error runs
(levels 0-4 x offset sign +/-) are batched. Initial errors are drawn at t0 (registered ranges).
Scores per run (time-weighted on a uniform 10 s grid after the 10 min exclusion):
  soc_rmse = RMSE over all cells and scored time, % SOC
  q_err    = mean over cells of |Q_est / Q_true - 1| at the window end, %
"""
import numpy as np

import eval_core as EC

RUNS = [(lv, sg) for lv in range(5) for sg in (1, -1)]
EXCL, SPAN = 600.0, 24 * 3600.0


def window(pk, t0):
    t = pk["t"]
    a = int(np.searchsorted(t, t0))
    b = int(np.searchsorted(t, t0 + EXCL + SPAN, side="right"))
    w = dict(pk)
    for k in ("t", "I", "phase"):
        w[k] = pk[k][a:b]
    for k in ("B", "V", "z"):
        w[k] = pk[k][:, a:b]
    w["events"] = [e for e in pk["events"] if t[a] <= e["t"] <= t[b - 1]]
    return w


def start_times(pk, n, seed):
    rng = np.random.default_rng(seed)
    hi = pk["t"][-1] - EXCL - SPAN
    return rng.uniform(0.0, hi, n)


def offset_zeroing(ia, ii, phase, t, settle=60.0):
    """Rest-time zeroing (comparison method): while the pack is parked (phase 'rest'), after `settle` seconds the
    running mean of the measured instantaneous current is taken as the offset; it is held until the next rest and
    subtracted from both current channels. Causal."""
    b = np.zeros_like(ia)
    R, T = ia.shape
    cur = np.zeros(R)
    acc = np.zeros(R); n = 0
    start = None
    for k in range(T):
        if phase[k] == "rest":
            if start is None:
                start, acc[:], n = t[k], 0.0, 0
            if t[k] - start >= settle:
                acc += ii[:, k]; n += 1
                cur = acc / n
        else:
            start = None
        b[:, k] = cur
    return ia - b, ii - b


def run_window(pk, bank, method, t0, seed, tune=None):
    w = window(pk, t0)
    N = w["V"].shape[0]
    R = len(RUNS)
    Cnom = bank.Qnom
    ia, ii, Vm, Ba = EC.measured(w, RUNS, Cnom, seed)
    base = method
    if method == "accurate_zero":
        ia, ii = offset_zeroing(ia, ii, w["phase"], w["t"])
        base = "accurate"
    z0, Q0 = EC.initial_errors(w, R, seed + 1)
    f = EC.make_filter(w, bank, base, R, z0, Q0, tune=tune)
    cut, top = EC.event_flags(w)
    t = w["t"]
    tg = np.arange(t[0] + EXCL, t[-1], 10.0)
    zs = np.empty((R, N, len(tg))); zt = np.empty((N, len(tg)))
    g = 0
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        while g < len(tg) and t[k] >= tg[g]:
            zs[:, :, g] = f.soc(); zt[:, g] = w["z"][:, k]; g += 1
    zs, zt = zs[:, :, :g], zt[:, :g]
    err = zs - zt[None]
    soc_rmse = np.sqrt(np.mean(err ** 2, axis=(1, 2))) * 100
    q_err = np.mean(np.abs(f.Q / w["Q"][None] - 1), axis=1) * 100
    return dict(soc_rmse=soc_rmse, q_err=q_err, cell_rmse=np.sqrt(np.mean(err ** 2, axis=2)) * 100)
