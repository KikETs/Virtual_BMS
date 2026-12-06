"""Re-test packs (supplement 29): end-region visits {none, top, bottom} x parking current {zero, idle}, 3 days.

Daily schedule (all conditions): trip 1, park 4-8 h, trip 2, park 4-8 h, evening charge, park to the end of the day
(at least 600 s if the day has overrun). Trips are pieces of the drive-cycle pool (25-45 min, mean 0.25-0.5 C).
- ends 'none'  : a trip is cut before the lowest true cell SOC would fall below 0.27; evening partial charge at 0.3 C
                 to a mean true SOC target U[0.70, 0.80], limited so that the highest cell stays <= 0.85.
- ends 'top'   : as 'none' but the evening charge is a full CC-CV charge (0.5 C, end current 0.05 C).
- ends 'bottom': trip 2 continues (60 min pieces, mean 0.3-0.7 C) until the pack discharge cut-off; evening partial
                 charge as 'none'.
- park 'zero'  : parked at zero current (phase 'rest', rest zeroing can act);
  park 'idle'  : parked with a 0.002 C discharge current (phase 'idle', same durations; rest zeroing cannot act).
                 (0.02 C in supplement 29 drained about 0.3 C per day; corrected in supplement 30.)
True SOC is used only to plan the driver's behaviour (trip cut, charge size), never given to the estimators.
Random numbers come from separate generators per (seed, day, purpose), so a pack number has the same cells, trips,
park lengths and charge targets in every condition.
"""
import numpy as np

import pack_sim as S
import plant as P
import scenarios as SC

Z_FLOOR, Z_CEIL, I_IDLE, I_PART = 0.27, 0.85, 0.002, 0.3


def run(n, spread, ends, park, seed, split, days=3):
    rng = np.random.default_rng(seed)
    pool = SC.drive_pool(split)
    soc_mean = float(rng.uniform(0.55, 0.80))
    q, r, soc = SC.sample_cells(n, spread, soc_mean, rng)
    cells = [P.Cell(soc0=float(soc[j]), h0=-1.0, qscale=float(q[j]), rscale=float(r[j])) for j in range(n)]
    pk = S.PackSim(cells, balancing="none")
    C, Q = pk.Cn, pk.Q
    day = 86400.0

    def z_now():
        return pk.rec[-1]["z"][:, -1].astype(float) if pk.rec else pk.soc0.copy()

    def do_park(seconds):
        if seconds <= 0:
            return
        if park == "zero":
            pk.rest(seconds)
            return
        # Supplement 31: a park that starts right after a discharge cut-off begins below 2.5 V (relaxation), so only a
        # crossing after the voltage has been at or above 2.5 V counts. After such a crossing the load is disconnected
        # (low-voltage disconnect) and the rest of the park is at zero current, labelled 'idle_off' (no rest zeroing),
        # so the schedule stays the same as in the zero-current condition.
        t = np.arange(0, seconds + 5.0, 10.0)
        I = np.full(len(t), I_IDLE * C); B = np.zeros((n, len(t)))
        sols, V, m = pk._solve_all(t, I, B)
        vmin = V.min(0)
        up = np.where(vmin >= S.VMIN)[0]
        k = None
        if len(up):
            dn = np.where(vmin[up[0]:] < S.VMIN)[0]
            k = int(up[0] + dn[0]) if len(dn) else None
        if k is None:
            pk._run_until(t, I, B, "idle", None, pre=(sols, V, m))
            return
        k = max(k, 1)
        _, Vc = pk._run_until(t[:k + 1], I[:k + 1], B[:, :k + 1], "idle", None)
        pk.events.append(dict(t=pk.t, kind="discharge_cutoff", cell=int(np.argmin(Vc[:, -1]))))
        rest_s = float(t[-1] - t[k])
        if rest_s > 0:
            tr = np.arange(0, rest_s + 5.0, 10.0)
            pk._run_until(tr, np.zeros(len(tr)), np.zeros((n, len(tr))), "idle_off", None)

    def drive_floor(prof):
        """Cut the profile (C-rate) before any cell's true SOC would go below Z_FLOOR."""
        z = z_now()
        cum = np.cumsum(prof) / 3600.0                                    # charge out, in units of C * 1 h
        zmin = np.min(z[:, None] - cum[None, :] * C / Q[:, None], axis=0)
        bad = np.where(zmin < Z_FLOOR)[0]
        k = int(bad[0]) if len(bad) else len(prof)
        if k >= 60:
            pk.drive(prof[:k] * C)

    def trip_profile(d, k):
        tr = np.random.default_rng([seed, d, k, 1])
        return SC.trip(pool, tr, float(tr.uniform(25, 45)), float(tr.uniform(0.25, 0.5)))

    def partial_charge(d):
        rc = np.random.default_rng([seed, d, 3])
        target = float(rc.uniform(0.70, 0.80))
        z = z_now()
        ah = min((target - z.mean()) * float(np.mean(Q)) / C, float(np.min((Z_CEIL - z) * Q / C)))   # units of C * 1 h
        if ah > 0.01:
            t = np.arange(0, ah / I_PART * 3600.0, 10.0)
            pk._run_until(t, np.full(len(t), -I_PART * C), np.zeros((n, len(t))), "charge_partial", "max")

    for d in range(days):
        rp = np.random.default_rng([seed, d, 4])
        p1, p2 = rp.uniform(4, 8, 2) * 3600.0
        drive_floor(trip_profile(d, 1))
        do_park(p1)
        if ends == "bottom":
            hit = pk.drive(trip_profile(d, 2) * C)
            i = 0
            while not hit and i < 12:
                tb = np.random.default_rng([seed, d, 2, 2 + i])
                hit = pk.drive(SC.trip(pool, tb, 60, float(tb.uniform(0.3, 0.7))) * C)
                i += 1
        else:
            drive_floor(trip_profile(d, 2))
        do_park(p2)
        if ends == "top":
            pk.charge(c_rate=0.5)
        else:
            partial_charge(d)
        do_park(max(600.0, (d + 1) * day - pk.t))
    res = pk.result()
    res["meta"] = dict(n=n, spread=spread, balancing="none", ends=ends, park=park, seed=seed, split=split,
                       soc_mean=soc_mean, q=q.tolist(), r=r.tolist(), soc0=soc.tolist())
    return res
