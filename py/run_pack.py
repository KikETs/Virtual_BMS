"""Run one virtual-pack scenario and save the true signals (npz). Sensor errors are added later, at evaluation.

python run_pack.py <out.npz> <n_cells> <spread> <balancing> <load> <seed> <split>
"""
import json
import sys
import time

import numpy as np

import pack_sim as S
import plant as P
import scenarios as SC


def run(n, spread, balancing, load, seed, split, days=3, rest_type="daily"):
    """rest_type (supplement 25): 'daily' = the scenario as registered in supplement 10; 'short' = every rest replaced
    by U[300, 600] s; 'none' = no rest phases at all. The rest-length draws of the scenario stay in the random stream
    for every type, so the drive sequence is drawn the same way."""
    rng = np.random.default_rng(seed)
    pool = SC.drive_pool(split)
    soc_mean = float(rng.uniform(0.55, 0.9))
    q, r, soc = SC.sample_cells(n, spread, soc_mean, rng)
    cells = [P.Cell(soc0=float(soc[j]), h0=-1.0, qscale=float(q[j]), rscale=float(r[j])) for j in range(n)]
    pk = S.PackSim(cells, balancing=balancing)
    C = pk.Cn
    day = 86400.0
    rest_rng = np.random.default_rng([seed, 25])
    pk_rest = pk.rest

    class _Rest:                                  # wraps pk.rest according to the rest type
        def __call__(self, seconds):
            if rest_type == "daily":
                pk_rest(seconds)
            elif rest_type == "short":
                pk_rest(float(rest_rng.uniform(300.0, 600.0)))
    pk.rest = _Rest()
    while pk.t < days * day:
        if load == "deep":
            hit = False
            while not hit and pk.t < days * day:
                hit = pk.drive(SC.trip(pool, rng, 60, float(rng.uniform(0.3, 0.7))) * C)
            pk.rest(float(rng.uniform(1800, 3600)))
            pk.charge(c_rate=0.5)
            pk.rest(float(rng.uniform(3600, 8 * 3600)))
        else:
            d0 = pk.t
            for _ in range(2):                                           # two trips, parked in between
                pk.drive(SC.trip(pool, rng, float(rng.uniform(25, 45)), float(rng.uniform(0.25, 0.5))) * C)
                pk.rest(float(rng.uniform(4, 8)) * 3600)
            if pk.t < (days - 1) * day:
                used = float(np.mean(pk.soc0 - pk.rec[-1]["z"][:, -1]))  # (only to size the partial charge)
                ah = float(rng.uniform(0.25, 0.35)) * C                  # partial charge by charge count, no end event
                secs = ah / (0.3 * C) * 3600
                t = np.arange(0, secs, 10.0)
                pk._run_until(t, np.full(len(t), -0.3 * C), np.zeros((n, len(t))), "charge_partial", "max")
                pk.rest(max(600.0, d0 + day - pk.t))
            else:
                pk.charge(c_rate=0.5)
                pk.rest(3600.0)
    res = pk.result()
    res["meta"] = dict(n=n, spread=spread, balancing=balancing, load=load, seed=seed, split=split, soc_mean=soc_mean,
                       q=q.tolist(), r=r.tolist(), soc0=soc.tolist(), rest_type=rest_type)
    return res


if __name__ == "__main__":
    out, n, spread, bal, load, seed, split = sys.argv[1:8]
    t0 = time.time()
    res = run(int(n), spread, bal, load, int(seed), split)
    ev = res.pop("events"); meta = res.pop("meta")
    np.savez_compressed(out, **{k: v for k, v in res.items() if k != "phase"}, phase=res["phase"].astype(str),
                        events=json.dumps(ev, default=float), meta=json.dumps(meta))
    print(f"{out}: {len(res['t'])} samples, {res['t'][-1] / 3600:.1f} h, {len(ev)} events, {time.time() - t0:.0f} s")
