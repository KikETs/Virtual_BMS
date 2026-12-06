"""True SOP and SOE of a virtual pack (supplement 25). Each cell's stored current history (pack current + balancing)
is re-simulated with the same plant model, phase by phase as pack_sim did (linear current interpolation in drive /
rest / CC phases, 10 s constant-current steps in CV phases), split at the evaluation times; at every evaluation time
the cell state is branched:
  SOP: max 10 s constant discharge current (<= 5 C) keeping the cell >= 2.5 V, max charge current (<= 2 C) keeping it
       <= 3.6 V, bisection to 1 % C; pack value = minimum over cells.
  SOE: 0.5 C constant-current discharge until the first cell reaches 2.5 V; pack energy = I * sum_j int V_j dt.
Check: the re-simulated voltage must match the stored voltage (max |dV| reported; registered limit 1 mV).
Usage: python truth_dec.py <pack.npz> [<pack.npz> ...]  -> <pack>_dec.npz next to each pack
"""
import json
import os
import sys
import time

import numpy as np
import pybamm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant as P
import pack_sim as S

SOP_EVERY, SOE_EVERY = 1800.0, 7200.0
VMIN, VMAX = 2.5, 3.6


def segments(t, phase):
    """Index ranges [a, b] of the stored phases (a new phase starts where the phase label changes or time repeats)."""
    cut = np.where((phase[1:] != phase[:-1]) | (np.diff(t) <= 0))[0] + 1
    st = np.r_[0, cut]; en = np.r_[cut - 1, len(t) - 1]
    return list(zip(st, en))


def eval_indices(t, every):
    out, nxt = [], every
    for k in range(len(t)):
        if t[k] >= nxt:
            out.append(k); nxt += every
    return out


class CellBranch:
    def __init__(self, cell):
        self.cell = cell
        pv = cell.values(); pv["Current function [A]"] = "[input]"
        pv["Lower voltage cut-off [V]"] = 1.0; pv["Upper voltage cut-off [V]"] = 4.3
        self.sim = pybamm.Simulation(pybamm.lithium_ion.SPMe(P.L.MODEL_OPTIONS), parameter_values=pv,
                                     solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))

    def pulse(self, sol, I, dt=10.0, npts=11):
        self.sim._solution = sol
        try:
            s = self.sim.step(dt, npts=npts, inputs={"Current function [A]": float(I)}, starting_solution=sol, save=False)
        except pybamm.SolverError:
            return None
        v = s["Voltage [V]"].entries[-npts:]
        return v

    def sop(self, sol, C):
        def ok_dis(I):
            v = self.pulse(sol, I); return v is not None and len(v) == 11 and v.min() >= VMIN
        def ok_chg(I):
            v = self.pulse(sol, -I); return v is not None and len(v) == 11 and v.max() <= VMAX
        out = []
        for ok, hi in ((ok_dis, 5.0 * C), (ok_chg, 2.0 * C)):
            if ok(hi):
                out.append(hi); continue
            lo = 0.0
            if not ok(lo + 1e-9):
                out.append(0.0); continue
            while hi - lo > 0.01 * C:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ok(mid) else (lo, mid)
            out.append(lo)
        return out

    def soe_trace(self, sol, I, tmax=4 * 3600.0, step=60.0):
        """Voltage trace (10 s grid) of a constant-current discharge from sol until V <= VMIN or tmax."""
        vs, s = [], sol
        tt = 0.0
        while tt < tmax:
            self.sim._solution = s
            try:
                s = self.sim.step(step, npts=7, inputs={"Current function [A]": float(I)}, starting_solution=s, save=False)
            except pybamm.SolverError:
                break
            v = s["Voltage [V]"].entries[-7:]
            vs.extend(v[1:].tolist()); tt += step
            if v.min() <= VMIN:
                break
        return np.array(vs)                                   # samples at 10, 20, ... s


def run_cell(pk, j, ev_sop, ev_soe, C):
    t, I, B, phase = pk["t"], pk["I"], pk["B"][j], pk["phase"]
    meta = pk["meta"]
    cell = P.Cell(soc0=float(meta["soc0"][j]), h0=-1.0, qscale=float(meta["q"][j]), rscale=float(meta["r"][j]))
    br = CellBranch(cell)
    model = pybamm.lithium_ion.SPMe(P.L.MODEL_OPTIONS)
    pv = cell.values(); pv["Lower voltage cut-off [V]"] = 1.0; pv["Upper voltage cut-off [V]"] = 4.3
    Vsim = np.full(len(t), np.nan)
    sop, soe = {}, {}
    evs = set(ev_sop) | set(ev_soe)
    last_sol = None
    for a, b in segments(t, phase):
        if phase[a] == "charge_cv":
            pvi = pv.copy(); pvi["Current function [A]"] = "[input]"
            sim = pybamm.Simulation(model, parameter_values=pvi, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
            sol = None
            for k in range(a, b + 1):
                sim._solution = sol
                sol = sim.step(S.DT_CV, npts=2, inputs={"Current function [A]": float(I[k] + B[k])}, starting_solution=sol, save=False)
                Vsim[k] = sol["Voltage [V]"].entries[-1]
                if k in evs:
                    if k in ev_sop: sop[k] = br.sop(sol, C)
                    if k in ev_soe: soe[k] = br.soe_trace(sol, 0.5 * C)
            model = model.set_initial_conditions_from(sol, inplace=False); last_sol = sol
            continue
        cuts = [k for k in range(a + 1, b) if k in evs]
        bounds = [a] + cuts + [b]
        for u, w in zip(bounds[:-1], bounds[1:]):
            tl = t[u:w + 1] - t[u]
            cur = I[u:w + 1] + B[u:w + 1]
            pvi = pv.copy(); pvi["Current function [A]"] = pybamm.Interpolant(tl, cur, pybamm.t, interpolator="linear")
            sol = pybamm.Simulation(model, parameter_values=pvi, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8)).solve(t_eval=tl, t_interp=tl)
            v = sol["Voltage [V]"].entries
            Vsim[u:u + len(v)] = v
            model = model.set_initial_conditions_from(sol, inplace=False); last_sol = sol
            if w in evs and w != b:
                if w in ev_sop: sop[w] = br.sop(sol, C)
                if w in ev_soe: soe[w] = br.soe_trace(sol, 0.5 * C)
        if b in evs:
            if b in ev_sop: sop[b] = br.sop(last_sol, C)
            if b in ev_soe: soe[b] = br.soe_trace(last_sol, 0.5 * C)
    dv = np.nanmax(np.abs(Vsim - pk["V"][j]))
    return sop, soe, float(dv)


def main(path):
    d = np.load(path, allow_pickle=False)
    pk = {k: d[k] for k in ("t", "I", "B", "V", "Q")}
    pk["phase"] = d["phase"].astype(str); pk["meta"] = json.loads(str(d["meta"]))
    pk["I"] = pk["I"].astype(float); pk["B"] = pk["B"].astype(float); pk["V"] = pk["V"].astype(float)
    N = pk["V"].shape[0]; C = float(np.mean(pk["Q"]))
    ev_sop, ev_soe = eval_indices(pk["t"], SOP_EVERY), eval_indices(pk["t"], SOE_EVERY)
    t0 = time.time()
    sops, soes, dvs = [], [], []
    for j in range(N):
        sop, soe, dv = run_cell(pk, j, ev_sop, ev_soe, C)
        sops.append(sop); soes.append(soe); dvs.append(dv)
    sop_dis = np.array([min(s[k][0] for s in sops) for k in ev_sop])
    sop_chg = np.array([min(s[k][1] for s in sops) for k in ev_sop])
    soe = []
    for k in ev_soe:
        tr = [s[k] for s in soes]
        n = min(len(x) for x in tr)                           # first cell to reach 2.5 V ends the discharge
        cut = [int(np.argmax(x <= VMIN)) if (x <= VMIN).any() else len(x) for x in tr]
        n = min(cut + [n])
        soe.append(0.5 * C * sum(np.sum(x[:n]) * 10.0 for x in tr) / 3600.0)
    out = path[:-4] + "_dec.npz"
    np.savez_compressed(out, sop_idx=np.array(ev_sop), sop_t=pk["t"][ev_sop], sop_dis=sop_dis, sop_chg=sop_chg,
                        soe_idx=np.array(ev_soe), soe_t=pk["t"][ev_soe], soe=np.array(soe), resim_max_dv=np.array(dvs))
    print(f"{os.path.basename(path)}: {len(ev_sop)} SOP, {len(ev_soe)} SOE, resim max |dV| {max(dvs) * 1e3:.3f} mV, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
