"""Evaluation harness for the virtual packs: measured signals, initial errors, running the estimators.

Measured signals (sensor errors are added here, never in the pack files):
- coulomb-counter current = interval-average true current (trapezoid on interpolated phases, step value on CV),
  then (1 + g) * i + b with the common error level (offset b in % of nominal 1 C, gain g);
- instantaneous current (for the ohmic term) = true sample value with the same error plus white noise;
- cell voltages = true + white noise, quantized; balancing currents are the BMS's own commands (exact).
- events = the BMS's own actions: discharge cut-off and end of a full charge (from the pack event list).
"""
import json

import numpy as np

import ecm as E
import estimators as ES

LEVELS = {0: (0.0, 0.0), 1: (0.25, 0.25), 2: (0.5, 0.5), 3: (1.0, 1.0), 4: (2.0, 1.0)}   # offset % of 1 C, gain %
SENS = dict(sig_v=0.001, lsb_v=0.001, sig_i_inst=0.002)   # V, V, fraction of 1 C   (to be registered)


def load_pack(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in ("t", "I", "B", "V", "z", "Q", "phase")}
    out["I"] = out["I"].astype(float); out["B"] = out["B"].astype(float); out["V"] = out["V"].astype(float)
    out["z"] = out["z"].astype(float)
    out["events"] = json.loads(str(d["events"]))
    out["meta"] = json.loads(str(d["meta"]))
    return out


def interval_average(x, phase):
    """x: (..., T) sample values; returns interval averages ending at each sample (first = sample value)."""
    cv = phase == "charge_cv"
    avg = np.empty_like(x)
    avg[..., 0] = x[..., 0]
    avg[..., 1:] = np.where(cv[1:], x[..., 1:], 0.5 * (x[..., 1:] + x[..., :-1]))
    return avg


def event_flags(pk):
    t = pk["t"]
    cut = np.zeros(len(t), bool); top = np.zeros(len(t), bool)
    for e in pk["events"]:
        k = int(np.searchsorted(t, e["t"] - 1e-6))
        k = min(k, len(t) - 1)
        # the event time is the last sample of the phase (several samples can share the time stamp; take the last)
        while k + 1 < len(t) and t[k + 1] == t[k] and pk["phase"][k + 1] == pk["phase"][k]:
            k += 1
        if e["kind"] == "discharge_cutoff":
            cut[k] = True
        elif e["kind"] == "charge_end":
            top[k] = True
    return cut, top


def measured(pk, runs, Cnom, seed):
    """runs: list of (level, sign). Returns ia (R,T), ii (R,T), Vm (R,N,T), Ba (N,T)."""
    rng = np.random.default_rng(seed)
    ph = pk["phase"]
    Ia = interval_average(pk["I"], ph)
    Ba = interval_average(pk["B"], ph)
    R, (N, T) = len(runs), pk["V"].shape
    ia = np.empty((R, T)); ii = np.empty((R, T)); Vm = np.empty((R, N, T))
    for r, (lv, sg) in enumerate(runs):
        off, gain = LEVELS[lv]
        b, g = sg * off / 100 * Cnom, gain / 100
        ia[r] = (1 + g) * Ia + b
        ii[r] = (1 + g) * pk["I"] + b + SENS["sig_i_inst"] * Cnom * rng.standard_normal(T)
        v = pk["V"] + SENS["sig_v"] * rng.standard_normal((N, T))
        Vm[r] = np.round(v / SENS["lsb_v"]) * SENS["lsb_v"]
    return ia, ii, Vm, Ba


def initial_errors(pk, R, seed):
    """Registered initial errors: common SOC error U[10, 20] % with random sign + individual N(0, 3 %);
    capacity x (1 +/- U[5, 10] %), random sign per cell. Returns z0 (R,N), Q0 (R,N)."""
    rng = np.random.default_rng(seed)
    N = pk["V"].shape[0]
    z_true, Q_true = pk["z"][:, 0], pk["Q"]
    c = rng.uniform(0.10, 0.20, R) * rng.choice([-1, 1], R)
    z0 = np.clip(z_true[None, :] + c[:, None] + 0.03 * rng.standard_normal((R, N)), 0.0, 1.0)
    Q0 = Q_true[None, :] * (1 + rng.uniform(0.05, 0.10, (R, N)) * rng.choice([-1, 1], (R, N)))
    return z0, Q0


METHODS = ["accurate", "common_model", "meandiff", "tang", "proposed", "abl_common", "abl_events"]


def make_filter(pk, bank, method, R, z0, Q0, tune=None):
    """Build one of the seven registered methods for a pack (filter models from the bank)."""
    meta = pk["meta"]
    N = pk["V"].shape[0]
    Cnom = bank.Qnom
    tab = ES.Tables(bank.ocv0, bank.M)
    nominal = bank.params(1.0, 1.0)
    accurate = [bank.params(q, r) for q, r in zip(meta["q"], meta["r"])]
    if method == "meandiff":
        return ES.MeanDiff(nominal, tab, Cnom, R, N, z0, Q0, tune=tune)
    # (model, common states, events, capacity update, capacity trigger)
    o = dict(accurate=(accurate, False, False, False, "events"),
             common_model=([nominal] * N, False, False, False, "events"),
             tang=([nominal] * N, False, False, True, "soc"),
             proposed=(accurate, True, True, True, "events"),
             abl_common=(accurate, True, False, False, "events"),
             abl_events=(accurate, False, True, True, "events"))[method]
    return ES.JointEKF(o[0], tab, Cnom, Cnom, R, z0, np.zeros((R, N)), Q0, common=o[1], events=o[2], capupd=o[3],
                       tune=tune, captrig=o[4])


def run_joint(pk, bank, method, runs, seed, tune=None, every=10):
    """Run one method on one pack for several (level, sign) runs; SOC and capacity estimates every `every` samples."""
    N = pk["V"].shape[0]
    Cnom = bank.Qnom
    R = len(runs)
    ia, ii, Vm, Ba = measured(pk, runs, Cnom, seed)
    z0, Q0 = initial_errors(pk, R, seed + 1)
    f = make_filter(pk, bank, method, R, z0, Q0, tune=tune)
    cut, top = event_flags(pk)
    t = pk["t"]
    keep = np.arange(0, len(t), every)
    zs = np.empty((R, N, len(keep))); Qs = np.empty((R, N, len(keep)))
    ki = 0
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k else 0.0
        f.step(dt, ia[:, k], ii[:, k], Ba[:, k], Vm[:, :, k], flags=dict(cut=cut[k], top=top[k]))
        if ki < len(keep) and keep[ki] == k:
            zs[:, :, ki] = f.soc(); Qs[:, :, ki] = f.Q; ki += 1
    return dict(t=t[keep], z=zs, Q=Qs, z_true=pk["z"][:, keep], Q_true=pk["Q"], state=f.state())
