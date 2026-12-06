"""Series LFP pack simulator built on the confirmed virtual cell (plant.py). Sign: current > 0 is discharge.

Cells in series carry the same pack current; each cell may also carry a balancing current b_j (> 0 drains the cell).
Given the currents, cells evolve independently, so each phase is simulated cell by cell and the pack-level rules
(cut-offs on the lowest / highest cell, charger CV on the highest cell, balancing) are applied on the results:
- drive / rest / CC charge: one solve per cell over the whole phase; when a pack limit is reached (lowest cell at the
  discharge cut-off, highest cell at the charge voltage) the phase is cut there and every cell is re-solved up to it;
- CV charge: stepping (DT_CV seconds, current from the highest cell) with balancing currents.
Cell states pass between phases with model.set_initial_conditions_from (checked exact). The discharge-capacity state
carries over too, so the true SOC is soc0 - D / Q with D cumulative.
"""
import numpy as np
import pybamm

import plant as P

VMIN, VMAX = 2.5, 3.6          # pack-level cell limits used by the virtual BMS hardware rules
DT_CV = 10.0


def _solver():
    return pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8)


class PackSim:
    def __init__(self, cells, balancing="none", i_bleed=None, i_active=None, bal_window=0.005):
        self.cells = cells                       # list of plant.Cell (soc0, h0, qscale, rscale, T_c)
        self.N = len(cells)
        self.balancing = balancing
        self.Q = np.array([c.Q for c in cells])
        self.soc0 = np.array([c.soc0 for c in cells])
        self.Cn = float(np.mean(self.Q))         # 1C current [A] of an average cell
        self.i_bleed = 0.02 * self.Cn if i_bleed is None else i_bleed      # passive bleed C/50
        self.i_active = 0.10 * self.Cn if i_active is None else i_active   # active transfer C/10
        self.bal_window = bal_window
        self.models = [pybamm.lithium_ion.SPMe(P.L.MODEL_OPTIONS) for _ in cells]
        self.t = 0.0
        self.rec = []
        self.events = []

    # ---- single-cell solves -------------------------------------------------------------------------------------
    def _values(self, j, current):
        pv = self.cells[j].values()
        pv["Current function [A]"] = current
        pv["Lower voltage cut-off [V]"] = 1.0
        pv["Upper voltage cut-off [V]"] = 4.3
        return pv

    def _solve(self, j, t, I):
        pv = self._values(j, pybamm.Interpolant(t, I, pybamm.t, interpolator="linear"))
        return pybamm.Simulation(self.models[j], parameter_values=pv, solver=_solver()).solve(t_eval=t, t_interp=t)

    def _store(self, t_local, I_pack, B, V, D, phase):
        z = self.soc0[:, None] - D / self.Q[:, None]
        self.rec.append(dict(t=self.t + t_local, I=I_pack, B=B, V=V, z=z, phase=np.full(len(t_local), phase, dtype=object)))

    def _commit(self, sols, t_local, I_pack, B, phase):
        n = min(len(s["Voltage [V]"].entries) for s in sols)
        V = np.array([s["Voltage [V]"].entries[:n] for s in sols])
        D = np.array([s["Discharge capacity [A.h]"].entries[:n] for s in sols])
        self._store(t_local[:n], I_pack[:n], B[:, :n], V, D, phase)
        for j, s in enumerate(sols):
            self.models[j] = self.models[j].set_initial_conditions_from(s, inplace=False)
        self.t += t_local[n - 1]
        return V

    def _solve_all(self, t, I, B):
        sols = [self._solve(j, t, I + B[j]) for j in range(self.N)]
        n = min(len(s["Voltage [V]"].entries) for s in sols)
        return sols, np.array([s["Voltage [V]"].entries[:n] for s in sols]), n

    @staticmethod
    def _first_hit(V, limit):
        if limit == "min":
            h = np.where(V.min(0) <= VMIN)[0]
        elif limit == "max":
            h = np.where(V.max(0) >= VMAX)[0]
        else:
            h = []
        return int(h[0]) if len(h) else None

    def _run_until(self, t, I, B, phase, limit, pre=None):
        """Solve every cell over (t, I + B_j); cut at the first pack-limit crossing (limit: 'min' or 'max' or None).

        A coarse step that crosses the limit is refined to 1 s, so the cut lands within 1 s of the crossing.
        If the solver stops early (its own 1.0 V / 4.3 V guard) without a pack limit, that is an error, not a cut-off.
        """
        sols, V, n = pre if pre is not None else self._solve_all(t, I, B)
        k = self._first_hit(V, limit)
        if k is None:
            if n < len(t):
                raise RuntimeError(f"{phase}: solver stopped at {t[n - 1]:.0f} s without a pack limit "
                                   f"(Vmin {V[:, -1].min():.3f}, Vmax {V[:, -1].max():.3f})")
            return False, self._commit(sols, t, I, B, phase)
        k = max(k, 1)
        if t[k] - t[k - 1] > 1.0:                                    # refine the crossing interval to 1 s
            tf = np.r_[t[:k], np.arange(t[k - 1] + 1.0, t[k], 1.0), t[k]]
            If = np.interp(tf, t, I)
            Bf = np.array([np.interp(tf, t, b) for b in B])
            _, Vf, _ = self._solve_all(tf, If, Bf)
            kf = self._first_hit(Vf, limit)
            t, I, B, k = tf, If, Bf, max(kf if kf is not None else len(tf) - 1, 1)
        sols, _, n = self._solve_all(t[:k + 1], I[:k + 1], B[:, :k + 1])
        if n < k + 1:
            raise RuntimeError(f"{phase}: solver stopped before the pack-limit crossing")
        V = self._commit(sols, t[:k + 1], I[:k + 1], B[:, :k + 1], phase)
        return True, V

    # ---- phases ---------------------------------------------------------------------------------------------------
    def drive(self, I_profile, dt=1.0):
        """Apply a pack current profile (1 s samples). Returns True if the lowest cell hit the discharge cut-off."""
        t = np.arange(len(I_profile)) * dt
        I = np.asarray(I_profile, float).copy()
        B = np.zeros((self.N, len(t)))
        # Regeneration limit (supplement 11): if regeneration would take the highest cell above VMAX before the pack
        # reaches the discharge cut-off, regeneration is switched off (friction braking) from the start of that
        # regeneration pulse to the end of the trip.
        while True:
            sols, V, n = self._solve_all(t, I, B)
            over = np.where(V.max(0) > VMAX)[0]
            kd = self._first_hit(V, "min")
            if len(over) and (kd is None or over[0] < kd):
                k = int(over[0])
                neg = np.where(I[:k + 1] < 0)[0]
                if not len(neg):
                    raise RuntimeError("drive: cell above VMAX without regeneration")
                a = int(neg[-1])
                while a > 0 and I[a - 1] < 0:
                    a -= 1
                I[a:] = np.maximum(I[a:], 0.0)
                self.events.append(dict(t=self.t + t[a], kind="regen_off", cell=int(np.argmax(V[:, k]))))
                continue
            break
        hit, V = self._run_until(t, I, B, "drive", "min", pre=(sols, V, n))
        if hit:
            self.events.append(dict(t=self.t, kind="discharge_cutoff", cell=int(np.argmin(V[:, -1]))))
        return hit

    def rest(self, seconds, dt=10.0):
        t = np.arange(0, seconds + dt / 2, dt)
        self._run_until(t, np.zeros(len(t)), np.zeros((self.N, len(t))), "rest", None)

    def charge(self, c_rate=0.5, i_end_c=0.05, max_hours=6.0):
        """CC until the highest cell reaches VMAX, then CV on the highest cell (with balancing) until |I| < i_end."""
        Icc = -c_rate * self.Cn
        t = np.arange(0, max_hours * 3600 + 1, 10.0)
        hit, V = self._run_until(t, np.full(len(t), Icc), np.zeros((self.N, len(t))), "charge_cc", "max")
        self.events.append(dict(t=self.t, kind="charge_cc_end", cell=int(np.argmax(V[:, -1]))))
        # CV: one stepping simulation per cell, built once
        sims = [pybamm.Simulation(self.models[j], parameter_values=self._values(j, "[input]"), solver=_solver()) for j in range(self.N)]
        sol = [None] * self.N
        i_end = i_end_c * self.Cn
        Ipack, v = Icc, V[:, -1].copy()
        rows = []
        def step_cells(idx, I, B):
            # Simulation.step falls back to its own last solution when starting_solution is None, so reset it each time
            # (otherwise every trial of the bisection would advance the cell)
            # a solver stop at its own 4.3 V guard counts as "above VMAX" (value None)
            out = {}
            for j in idx:
                sims[j]._solution = sol[j]
                try:
                    out[j] = sims[j].step(DT_CV, npts=2, inputs={"Current function [A]": float(I + B[j])}, starting_solution=sol[j], save=False)
                except pybamm.SolverError:
                    out[j] = None
            return out

        def vend(r):
            return max(np.inf if s is None else s["Voltage [V]"].entries[-1] for s in r.values())

        for _ in range(int(max_hours * 3600 / DT_CV)):
            B = self._balancing_currents(v)
            # CV on the highest cell: choose the pack current (bisection) so that no cell ends the step above VMAX.
            # The search starts with the cells within 30 mV of the top; if any other cell then ends above VMAX, it is
            # added and the step is searched again (supplement 11).
            top = set(j for j in range(self.N) if v[j] >= v.max() - 0.03)
            while True:
                lo, hi = Icc, 0.0                     # lo charges hardest
                if vend(step_cells(top, lo, B)) <= VMAX:
                    Ipack = lo
                else:
                    for _b in range(12):
                        mid = 0.5 * (lo + hi)
                        if vend(step_cells(top, mid, B)) > VMAX:
                            lo = mid
                        else:
                            hi = mid
                    Ipack = hi
                if abs(Ipack) < i_end:
                    break
                res = step_cells(range(self.N), Ipack, B)
                bad = {j for j, s in res.items() if s is None or s["Voltage [V]"].entries[-1] > VMAX + 1e-3}
                if not bad or bad <= top:
                    break
                top |= bad
            if abs(Ipack) < i_end:
                break
            if any(s is None for s in res.values()):
                raise RuntimeError("charge_cv: a cell exceeded the solver voltage guard")
            for j in range(self.N):
                sol[j] = res[j]
            v = np.array([s["Voltage [V]"].entries[-1] for s in sol])
            d = np.array([s["Discharge capacity [A.h]"].entries[-1] for s in sol])
            rows.append((DT_CV * (len(rows) + 1), Ipack, B, v, d))
        if rows:
            tl = np.array([r[0] for r in rows])
            self._store(tl, np.array([r[1] for r in rows]), np.array([r[2] for r in rows]).T, np.array([r[3] for r in rows]).T,
                        np.array([r[4] for r in rows]).T, "charge_cv")
            for j in range(self.N):
                self.models[j] = self.models[j].set_initial_conditions_from(sol[j], inplace=False)
            self.t += tl[-1]
        self.events.append(dict(t=self.t, kind="charge_end", cell=int(np.argmax(v))))

    def _balancing_currents(self, v):
        B = np.zeros(self.N)
        if self.balancing == "passive":
            B[v > v.min() + self.bal_window] = self.i_bleed
        elif self.balancing == "active" and v.max() - v.min() > self.bal_window:
            hi, lo = int(np.argmax(v)), int(np.argmin(v))
            B[hi], B[lo] = self.i_active, -0.9 * self.i_active          # 90 % transfer efficiency
        return B

    # ---- output ---------------------------------------------------------------------------------------------------
    def result(self):
        out = {k: np.concatenate([r[k] for r in self.rec]) for k in ("t", "I", "phase")}
        for k in ("B", "V", "z"):
            out[k] = np.concatenate([r[k] for r in self.rec], axis=1)
        out["Q"] = self.Q
        out["events"] = self.events
        return out
