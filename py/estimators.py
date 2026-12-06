"""Pack state estimators on the shared equivalent-circuit model (ecm.py). Batched over R runs of the same pack
(different sensor-error levels / signs / initial errors). Sign: current > 0 is discharge.

Inputs per run r and sample k (1 s records; dt may be 0 at phase joins, then the sample is skipped):
  ia[r, k]   measured pack current, interval average over (t_{k-1}, t_k]  (coulomb counter), A
  ii[r, k]   measured pack current, instantaneous at t_k, A
  B[j, k]    commanded balancing current of cell j (interval average; known to the BMS), A
  Vm[r, j, k] measured cell voltages, V

JointEKF (one class, options select the method):
  state per cell: SOC z_j and hysteresis h_j (RC voltages are deterministic functions of the current)
  common=True adds the shared current offset b [A] and gain error g:  i_true = (i_meas - b) / (1 + g)
  per-cell parameter filter (dual EKF) for capacity Q_j and R0_j (Plett's total-derivative form for Q)
  events=True: pseudo-measurement z = z_evt at the discharge cut-off (lowest cell) and at the end of a full charge
               (highest cell); values and spreads come from the tuning packs
  capupd=True: capacity measurement Q_j = (charge through cell j) / (z_j before - z_j after) between two events
               that are at least dz_min apart (posterior SOCs at the events)
Methods: accurate independent = JointEKF(accurate models); common-model independent = JointEKF(nominal models);
proposed = common + events + capupd; ablations = common only / events + capupd only.
"""
import numpy as np

import ecm as E


class Tables:
    def __init__(self, ocv0, M):
        self.ocv0, self.M = np.asarray(ocv0), np.asarray(M)
        self.docv, self.dM = E.slope_table(self.ocv0), E.slope_table(self.M)

    def f(self, z):
        zc = np.clip(z, E.ZG[0], E.ZG[-1])
        return (np.interp(zc, E.ZG, self.ocv0), np.interp(zc, E.ZG, self.M),
                np.interp(zc, E.ZG, self.docv), np.interp(zc, E.ZG, self.dM))


class TablesN:
    """Per-cell OCV tables (real datasets, supplement 20): ocv0, M of shape (N, G) on the uniform grid E.ZG.
    f(z) takes z of shape (..., N) and returns the four tables evaluated cell by cell (linear interpolation,
    clipped to the grid like np.interp)."""
    def __init__(self, ocv0, M):
        self.ocv0, self.M = np.atleast_2d(np.asarray(ocv0, float)), np.atleast_2d(np.asarray(M, float))
        self.docv = np.stack([E.slope_table(o) for o in self.ocv0])
        self.dM = np.stack([E.slope_table(m) for m in self.M])
        self.z0, self.dz, self.G = float(E.ZG[0]), float(E.ZG[1] - E.ZG[0]), len(E.ZG)
        self.cells = np.arange(self.ocv0.shape[0])

    def f(self, z):
        zc = np.clip(z, E.ZG[0], E.ZG[-1])
        u = (zc - self.z0) / self.dz
        i = np.clip(np.floor(u).astype(int), 0, self.G - 2)
        w = u - i
        c = self.cells
        def g(tab):
            return tab[c, i] * (1 - w) + tab[c, i + 1] * w
        return g(self.ocv0), g(self.M), g(self.docv), g(self.dM)


class RMap:
    """Re-test 2: per-cell series resistance tables R0(z, |i| / Qref) for discharge and charge (ecm_rmap.py).
    eval(z, i) with z, i of shape (R, N) -> R0, dR0/dz, dR0/di (derivatives of the bilinear interpolation, zero
    where clamped)."""
    def __init__(self, params):
        k = params[0]["knots"]
        self.zd, self.cd, self.zc, self.cc = (np.asarray(k[n], float) for n in ("zd", "cd", "zc", "cc"))
        self.Rd = np.stack([np.asarray(p["rd_map"], float) for p in params])
        self.Rc = np.stack([np.asarray(p["rc_map"], float) for p in params])
        self.Qr = np.array([p["Qref"] for p in params], float)
        self.cells = np.arange(len(params))

    def _bil(self, tab, zk, ck, z, c):
        n = np.broadcast_to(self.cells, z.shape)
        zc = np.clip(z, zk[0], zk[-1]); cc = np.clip(c, ck[0], ck[-1])
        iz = np.clip(np.searchsorted(zk, zc) - 1, 0, len(zk) - 2)
        ic = np.clip(np.searchsorted(ck, cc) - 1, 0, len(ck) - 2)
        hz, hc = zk[iz + 1] - zk[iz], ck[ic + 1] - ck[ic]
        wz, wc = (zc - zk[iz]) / hz, (cc - ck[ic]) / hc
        t00, t10, t01, t11 = tab[n, iz, ic], tab[n, iz + 1, ic], tab[n, iz, ic + 1], tab[n, iz + 1, ic + 1]
        v = (1 - wz) * (1 - wc) * t00 + wz * (1 - wc) * t10 + (1 - wz) * wc * t01 + wz * wc * t11
        dz = ((1 - wc) * (t10 - t00) + wc * (t11 - t01)) / hz * ((z > zk[0]) & (z < zk[-1]))
        dc = ((1 - wz) * (t01 - t00) + wz * (t11 - t10)) / hc * ((c > ck[0]) & (c < ck[-1]))
        return v, dz, dc

    def eval(self, z, i):
        z = np.asarray(z, float); i = np.broadcast_to(np.asarray(i, float), z.shape)
        c = np.abs(i) / self.Qr
        vd, zd, cd = self._bil(self.Rd, self.zd, self.cd, z, c)
        vc, zc, cc = self._bil(self.Rc, self.zc, self.cc, z, c)
        dis = i >= 0
        return (np.where(dis, vd, vc), np.where(dis, zd, zc), np.where(dis, cd, -cc) / self.Qr)


DEFAULT_TUNE = dict(
    sig_v=0.010,          # measurement noise incl. model error, V (state filter)
    sig_vt=0.050,         # measurement noise seen by the parameter filter, V
    sig_iproc=0.02,       # process noise on the cell current, in C (enters z)
    sig_h=1e-3,           # process noise on h per step
    p0_z=0.20, p0_h=1.0,  # initial standard deviations
    p0_b=0.02, p0_g=0.01, # common offset (in C) and gain, initial SD
    rw_b=1e-5, rw_g=1e-6, # random-walk SD per step (offset in C)
    p0_Q=0.10, p0_R=0.30, # parameter filter initial relative SD
    rw_Q=1e-6, rw_R=1e-5, # parameter random walk, relative per step
    sig_cut=0.017, sig_top=0.001,  # event pseudo-measurement SD: true SOC of the limiting cell in the tuning packs
    z_cut=0.035, z_top=0.999,      # (discharge cut-off n 165: mean 0.0356, SD 0.0165; charge end n 227: 0.9991, 0.0009)
    soc_hi=0.8, soc_lo=0.3,        # balancing-current-ratio method: two-point capacity update between mean SOC 80 % and 30 %
    dz_min=0.5,           # minimum SOC swing for a capacity measurement
    p0_dz=0.05, sig_iproc_d=0.005,  # mean-difference method: initial SD of the SOC differences, their process noise (C)
    vcut=2.5, vtop=3.6, i_end_c=0.05,
    z_floor=0.0,          # supplement 13: lower bound on the end-point SOC SD used in the capacity-measurement variance
)


class JointEKF:
    def __init__(self, params, tables, Qnom, Cn, R, z0, h0, Q0, R00=None, common=False, events=False, capupd=False,
                 tune=None, captrig="events", topreset=False):
        """params: list of per-cell ECM parameter dicts (filter's model); z0, h0, Q0: (R, N) initial estimates."""
        self.tn = dict(DEFAULT_TUNE, **(tune or {}))
        tn = self.tn
        self.T = tables
        self.N = len(params)
        self.R = R
        self.Cn = Cn
        self.common, self.events, self.capupd = common, events, capupd
        self.topreset = topreset          # supplement 25: full-charge reset of every cell (field practice)
        self.captrig = captrig            # 'events' (proposed) or 'soc' (balancing-current-ratio method, Tang et al.)
        self.armed = np.zeros(R, bool)    # 'soc' trigger: mean SOC was above soc_hi since the last measurement
        P = {k: np.array([p[k] for p in params]) for k in E.PNAMES}
        self.R0d0, self.R0c0 = P["R0d"], P["R0c"]
        self.a1, self.a2 = None, None
        self.R1, self.t1, self.R2, self.t2, self.gam = P["R1"], P["tau1"], P["R2"], P["tau2"], P["gamma"]
        self.rmap = RMap(params) if "rd_map" in params[0] else None     # re-test 2: R0(z, |i|) tables
        N = self.N
        self.n = 2 * N + (2 if common else 0)
        self.x = np.zeros((R, self.n))
        self.x[:, :N], self.x[:, N:2 * N] = z0, h0
        idx = np.arange(N)
        if common:                        # dense covariance over [z_1..z_N, h_1..h_N, b, g]
            self.P = np.zeros((R, self.n, self.n))
            self.P[:, idx, idx] = tn["p0_z"] ** 2
            self.P[:, N + idx, N + idx] = tn["p0_h"] ** 2
            self.P[:, 2 * N, 2 * N] = (tn["p0_b"] * Cn) ** 2
            self.P[:, 2 * N + 1, 2 * N + 1] = tn["p0_g"] ** 2
        else:                             # cells stay uncorrelated: one 2x2 block [z_j, h_j] per cell
            self.Pb = np.zeros((R, N, 2, 2))
            self.Pb[..., 0, 0] = tn["p0_z"] ** 2
            self.Pb[..., 1, 1] = tn["p0_h"] ** 2
        self.v1 = np.zeros((R, N)); self.v2 = np.zeros((R, N))
        # parameter filter: theta = [Q, R0 scale]; R0 scale multiplies both R0d and R0c of the model
        self.Q = np.array(Q0, float).copy()
        self.rs = np.ones((R, N)) if R00 is None else np.array(R00, float)
        self.Pt = np.zeros((R, N, 2, 2))
        self.Pt[..., 0, 0] = (tn["p0_Q"] * self.Q) ** 2
        self.Pt[..., 1, 1] = tn["p0_R"] ** 2
        self.sQ = np.zeros((R, N))        # total derivative dz/dQ
        # event bookkeeping for capacity measurements
        self.last_evt = None              # (z_post copy, var copy, charge counter copy)
        self.qcount = np.zeros((R, N))    # corrected charge through each cell since start, Ah
        self.prev_ii = None
        self.in_drive_cut = False

    # ------------------------------------------------------------------------------------------------------------
    def _cell_current(self, i_meas, B):
        if self.common:
            b, g = self.x[:, 2 * self.N], self.x[:, 2 * self.N + 1]
            return ((i_meas - b) / (1.0 + g))[:, None] + B[None, :]
        return i_meas[:, None] + B[None, :]

    def step(self, dt, ia, ii, B, Vm, flags=None):
        """One sample. ia, ii: (R,), B: (N,), Vm: (R, N). flags: dict with 'cut' / 'top' event booleans."""
        tn, N, R = self.tn, self.N, self.R
        if dt <= 0:
            return
        # ---------- time update
        ic = self._cell_current(ia, B)                                   # (R, N)
        self.qcount += ic * dt / 3600.0
        z, h = self.x[:, :N], self.x[:, N:2 * N]
        dz = ic * dt / (3600.0 * self.Q)
        A = np.exp(-np.abs(ic) * self.gam * dt / (3600.0 * self.Q))
        F_h = A
        self.x[:, :N] = z - dz
        self.x[:, N:2 * N] = np.clip(A * h - (1 - A) * np.sign(ic), -1, 1)
        a1, a2 = np.exp(-dt / self.t1), np.exp(-dt / self.t2)
        self.v1 = a1 * self.v1 + self.R1 * (1 - a1) * ic
        self.v2 = a2 * self.v2 + self.R2 * (1 - a2) * ic
        self.sQ = self.sQ + ic * dt / (3600.0 * self.Q ** 2)
        idx = np.arange(N)
        qz = (tn["sig_iproc"] * self.Cn * dt / (3600.0 * self.Q)) ** 2
        self.Pt[..., 0, 0] += (tn["rw_Q"] * self.Q) ** 2
        self.Pt[..., 1, 1] += tn["rw_R"] ** 2
        icI = self._cell_current(ii, B)
        if self.rmap is None:
            R0m = np.where(icI >= 0, self.R0d0, self.R0c0)
            dR0z = dR0i = None
        else:
            R0m, dR0z, dR0i = self.rmap.eval(self.x[:, :N], icI)
        if not self.common:
            # ---------- independent cells: 2x2 blocks, F = diag(1, A)
            Pb = self.Pb
            Pb[..., 0, 1] *= F_h; Pb[..., 1, 0] *= F_h; Pb[..., 1, 1] *= F_h ** 2
            Pb[..., 0, 0] += qz; Pb[..., 1, 1] += tn["sig_h"] ** 2
            z, h = self.x[:, :N], self.x[:, N:2 * N]
            U, M, dU, dM = self.T.f(z)
            R0 = R0m * self.rs
            e = Vm - (U + M * h - R0 * icI - self.v1 - self.v2)
            Hz = dU + dM * h
            if dR0z is not None:
                Hz = Hz - dR0z * self.rs * icI
            PH0 = Pb[..., 0, 0] * Hz + Pb[..., 0, 1] * M
            PH1 = Pb[..., 1, 0] * Hz + Pb[..., 1, 1] * M
            S = Hz * PH0 + M * PH1 + tn["sig_v"] ** 2
            K0, K1 = PH0 / S, PH1 / S
            self.x[:, :N] += K0 * e
            self.x[:, N:2 * N] += K1 * e
            # P -= K (H P);  H P = [PH0, PH1] (P symmetric)
            Pb[..., 0, 0] -= K0 * PH0; Pb[..., 0, 1] -= K0 * PH1
            Pb[..., 1, 0] -= K1 * PH0; Pb[..., 1, 1] -= K1 * PH1
            Pb[..., 0, 1] = Pb[..., 1, 0] = 0.5 * (Pb[..., 0, 1] + Pb[..., 1, 0])
            Lz = K0
        else:
            # ---------- dense covariance with the shared offset and gain
            # F = D + G: D diagonal (1 for z and the common states, A for h), G has the dz/db, dz/dg columns
            n = self.n
            b, g = self.x[:, 2 * N], self.x[:, 2 * N + 1]
            Fd = np.ones((R, n)); Fd[:, N:2 * N] = F_h
            Gb = np.zeros((R, n)); Gg = np.zeros((R, n))
            Gb[:, :N] = (dt / (3600.0 * self.Q)) / (1 + g)[:, None]
            Gg[:, :N] = (dt / (3600.0 * self.Q)) * ((ia - b) / (1 + g) ** 2)[:, None]
            P = self.P
            GP = Gb[:, :, None] * P[:, None, 2 * N, :] + Gg[:, :, None] * P[:, None, 2 * N + 1, :]   # G P
            A_ = GP * Fd[:, None, :]                                                                 # G P D
            GPG = GP[:, :, 2 * N][:, :, None] * Gb[:, None, :] + GP[:, :, 2 * N + 1][:, :, None] * Gg[:, None, :]
            P = P * Fd[:, :, None] * Fd[:, None, :] + A_ + A_.transpose(0, 2, 1) + GPG
            P[:, idx, idx] += qz
            P[:, N + idx, N + idx] += tn["sig_h"] ** 2
            P[:, 2 * N, 2 * N] += (tn["rw_b"] * self.Cn) ** 2
            P[:, 2 * N + 1, 2 * N + 1] += tn["rw_g"] ** 2
            z, h = self.x[:, :N], self.x[:, N:2 * N]
            U, M, dU, dM = self.T.f(z)
            R0 = R0m * self.rs
            e = Vm - (U + M * h - R0 * icI - self.v1 - self.v2)
            Hz = dU + dM * h
            Ri = R0                                                      # d(R0 i)/di
            if dR0z is not None:
                Hz = Hz - dR0z * self.rs * icI
                Ri = R0 + dR0i * self.rs * icI
            H = np.zeros((R, N, n))
            H[:, idx, idx] = Hz
            H[:, idx, N + idx] = M
            H[:, :, 2 * N] = Ri / (1 + g)[:, None]
            H[:, :, 2 * N + 1] = Ri * ((ii - b) / (1 + g) ** 2)[:, None]
            HP = H @ P                                                   # (R, N, n)
            S = HP @ H.transpose(0, 2, 1)
            S[:, idx, idx] += tn["sig_v"] ** 2
            K = np.linalg.solve(S, HP).transpose(0, 2, 1)                # (R, n, N) = P H' S^-1
            self.x += (K @ e[:, :, None])[:, :, 0]
            P = P - K @ HP
            self.P = 0.5 * (P + P.transpose(0, 2, 1))
            Lz = K[:, idx, idx]
        # ---------- parameter filter (per cell, uses the same innovation)
        Ct = np.stack([Hz * self.sQ, -R0m * icI], -1)                    # (R, N, 2)
        St = np.einsum("rni,rnij,rnj->rn", Ct, self.Pt, Ct) + tn["sig_vt"] ** 2
        Kt = np.einsum("rnij,rnj->rni", self.Pt, Ct) / St[..., None]
        th = np.stack([self.Q, self.rs], -1) + Kt * e[..., None]
        self.Q = np.clip(th[..., 0], 0.5 * self.Cn, 1.5 * self.Cn)
        self.rs = np.clip(th[..., 1], 0.2, 5.0)
        self.Pt = self.Pt - np.einsum("rni,rnj->rnij", Kt, np.einsum("rni,rnij->rnj", Ct, self.Pt))
        self.sQ = self.sQ - Lz * Hz * self.sQ
        # ---------- two-point capacity update on mean-SOC thresholds (balancing-current-ratio method)
        if self.capupd and self.captrig == "soc":
            zm = self.x[:, :N].mean(1)
            hi = (zm >= tn["soc_hi"]) & ~self.armed
            if hi.any():
                self._anchor(hi)
            lo = (zm <= tn["soc_lo"]) & self.armed
            if lo.any():
                self._capacity_measurement(runs=lo)
        # ---------- full-charge reset (supplement 25): every cell set to z_top, SOC variance reset to sig_top^2
        if self.topreset and flags and flags.get("top"):
            if self.topreset == "limit":           # post-hoc variant: only the highest-voltage cell is full
                self._top_reset_limit(np.argmax(Vm, 1))
            else:
                self._top_reset()
        # ---------- events
        if self.events and flags:
            for kind in ("cut", "top"):
                if flags.get(kind):
                    j = np.argmin(Vm, 1) if kind == "cut" else np.argmax(Vm, 1)
                    self._pseudo(j, tn["z_" + kind], tn["sig_" + kind])
                    if self.capupd:
                        self._capacity_measurement()

    def _top_reset(self):
        N, tn = self.N, self.tn
        self.x[:, :N] = tn["z_top"]
        idx = np.arange(N)
        if self.common:
            self.P[:, idx, :] = 0.0; self.P[:, :, idx] = 0.0
            self.P[:, idx, idx] = tn["sig_top"] ** 2
        else:
            self.Pb[..., 0, 0] = tn["sig_top"] ** 2; self.Pb[..., 0, 1] = 0.0; self.Pb[..., 1, 0] = 0.0
        self.sQ[:] = 0.0

    def _top_reset_limit(self, j):
        """Post-hoc variant (supplement 28): reset only cell j (per run) to z_top with SOC variance sig_top^2."""
        N, tn, r = self.N, self.tn, np.arange(self.R)
        self.x[r, j] = tn["z_top"]
        if self.common:
            self.P[r, j, :] = 0.0; self.P[r, :, j] = 0.0
            self.P[r, j, j] = tn["sig_top"] ** 2
        else:
            self.Pb[r, j, 0, 0] = tn["sig_top"] ** 2; self.Pb[r, j, 0, 1] = 0.0; self.Pb[r, j, 1, 0] = 0.0
        self.sQ[r, j] = 0.0

    def _pseudo(self, j, zval, sig):
        """Scalar pseudo-measurement z_j = zval for cell j (per run)."""
        R = self.R
        r = np.arange(R)
        if not self.common:
            B = self.Pb[r, j]                                            # (R, 2, 2) block of cell j
            s = B[:, 0, 0] + sig ** 2
            K = B[:, :, 0] / s[:, None]                                  # gains on z_j, h_j
            e = zval - self.x[r, j]
            self.x[r, j] += K[:, 0] * e
            self.x[r, self.N + j] += K[:, 1] * e
            self.Pb[r, j] = B - K[:, :, None] * B[:, None, 0, :]
            return
        Pj = self.P[r, :, j]                                             # (R, n)
        s = self.P[r, j, j] + sig ** 2
        K = Pj / s[:, None]
        e = zval - self.x[r, j]
        self.x += K * e[:, None]
        self.P = self.P - K[:, :, None] * Pj[:, None, :]
        self.P = 0.5 * (self.P + self.P.transpose(0, 2, 1))

    def _anchor(self, runs):
        """Store the first point of a two-point capacity measurement for the selected runs ('soc' trigger)."""
        N = self.N
        if self.last_evt is None:
            self.last_evt = (self.x[:, :N].copy(), self.zvar(), self.qcount.copy())
        z1, v1, q1 = self.last_evt
        z1[runs] = self.x[runs, :N]; v1[runs] = self.zvar()[runs]; q1[runs] = self.qcount[runs]
        self.armed |= runs

    def _capacity_measurement(self, runs=None):
        N = self.N
        z = self.x[:, :N].copy()
        var = self.zvar()
        q = self.qcount.copy()
        if self.last_evt is not None:
            z1, v1, q1 = self.last_evt
            dzs = z1 - z
            dq = q - q1                                                  # charge out of the cell, Ah
            ok = np.abs(dzs) >= self.tn["dz_min"]
            if runs is not None:
                ok &= runs[:, None]
            Qm = np.where(ok, dq / np.where(ok, dzs, 1.0), self.Q)
            f2 = self.tn["z_floor"] ** 2
            vQ = Qm ** 2 * (np.maximum(v1, f2) + np.maximum(var, f2)) / np.maximum(dzs ** 2, 1e-6)
            # scalar update of the Q component of the parameter filter
            s = self.Pt[..., 0, 0] + vQ
            k0 = self.Pt[..., 0, 0] / s
            k1 = self.Pt[..., 1, 0] / s
            innov = np.where(ok, Qm - self.Q, 0.0)
            self.Q = np.clip(self.Q + k0 * innov, 0.5 * self.Cn, 1.5 * self.Cn)
            self.rs = np.clip(self.rs + k1 * innov, 0.2, 5.0)
            okf = ok.astype(float)
            P00, P01, P11 = self.Pt[..., 0, 0].copy(), self.Pt[..., 0, 1].copy(), self.Pt[..., 1, 1].copy()
            self.Pt[..., 0, 0] = P00 - okf * k0 * P00
            self.Pt[..., 0, 1] = P01 - okf * k0 * P01
            self.Pt[..., 1, 0] = self.Pt[..., 0, 1]
            self.Pt[..., 1, 1] = P11 - okf * k1 * P01
        if runs is None:
            self.last_evt = (z, var, q)
        else:
            self.armed &= ~runs

    def soc(self):
        return self.x[:, :self.N]

    def zvar(self):
        if self.common:
            return self.P[:, np.arange(self.N), np.arange(self.N)].copy()
        return self.Pb[..., 0, 0].copy()

    def state(self):
        out = dict(z=self.x[:, :self.N].copy(), Q=self.Q.copy(), rs=self.rs.copy())
        if self.common:
            out["b"] = self.x[:, 2 * self.N].copy(); out["g"] = self.x[:, 2 * self.N + 1].copy()
        return out


class MeanDiff:
    """Mean-difference (bar-delta) estimator (Plett; Dai et al.): one mean-cell joint filter on the average cell voltage
    (JointEKF with N = 1, nominal model) plus per-cell difference filters.
      cell SOC z_j = zbar + dz_j,  1 / Q_j = 1 / Qbar + dq_j,  R0_j = R0bar * (rs_bar + dr_j)
      dz_j(k) = dz_j(k-1) - dt / 3600 * [ (i + B_j) * dq_j + (B_j - Bbar) / Qbar ]
      V_j = U(z_j) + M(z_j) * hbar - R0_j * i_j - v1bar - v2bar
    Difference states use a scalar EKF each; [dq_j, dr_j] use a dual parameter filter with the total derivative of dz
    with respect to dq (same form as JointEKF)."""

    def __init__(self, param_nom, tables, Cn, R, N, z0, Q0, tune=None):
        self.tn = dict(DEFAULT_TUNE, **(tune or {}))
        self.T, self.N, self.R, self.Cn = tables, N, R, Cn
        zbar0, Qbar0 = z0.mean(1), Q0.mean(1)
        self.mean = JointEKF([param_nom], tables, Cn, Cn, R, zbar0[:, None], np.zeros((R, 1)), Qbar0[:, None], tune=tune)
        self.dz = z0 - zbar0[:, None]
        self.dq = 1.0 / Q0 - 1.0 / Qbar0[:, None]
        self.dr = np.zeros((R, N))
        tn = self.tn
        self.Pz = np.full((R, N), tn["p0_dz"] ** 2)
        self.Pt = np.zeros((R, N, 2, 2))
        self.Pt[..., 0, 0] = (tn["p0_Q"] / Cn) ** 2
        self.Pt[..., 1, 1] = tn["p0_R"] ** 2
        self.s = np.zeros((R, N))
        self.R0d, self.R0c = param_nom["R0d"], param_nom["R0c"]

    def step(self, dt, ia, ii, B, Vm, flags=None):
        if dt <= 0:
            return
        tn, m = self.tn, self.mean
        Bbar = B.mean()
        m.step(dt, ia, ii, np.array([Bbar]), Vm.mean(1, keepdims=True))
        zbar, hbar, Qbar = m.x[:, 0], m.x[:, 1], m.Q[:, 0]
        ic = ia[:, None] + B[None, :]
        # difference time update
        self.dz = self.dz - dt / 3600.0 * (ic * self.dq + (B[None, :] - Bbar) / Qbar[:, None])
        self.s = self.s - dt / 3600.0 * ic
        self.Pz += (tn["sig_iproc_d"] * self.Cn * dt / (3600.0 * Qbar[:, None])) ** 2
        self.Pt[..., 0, 0] += (tn["rw_Q"] / self.Cn) ** 2
        self.Pt[..., 1, 1] += tn["rw_R"] ** 2
        # measurement update with each cell voltage
        z = zbar[:, None] + self.dz
        U, M, dU, dM = self.T.f(z)
        icI = ii[:, None] + B[None, :]
        R0n = np.where(icI >= 0, self.R0d, self.R0c)
        R0 = R0n * (m.rs[:, :1] + self.dr)
        Vp = U + M * hbar[:, None] - R0 * icI - m.v1 - m.v2
        e = Vm - Vp
        Hz = dU + dM * hbar[:, None]
        S = Hz ** 2 * self.Pz + tn["sig_v"] ** 2
        K = self.Pz * Hz / S
        self.dz += K * e
        self.Pz *= (1 - K * Hz)
        Ct = np.stack([Hz * self.s, -R0n * icI], -1)
        St = np.einsum("rni,rnij,rnj->rn", Ct, self.Pt, Ct) + tn["sig_vt"] ** 2
        Kt = np.einsum("rnij,rnj->rni", self.Pt, Ct) / St[..., None]
        self.dq += Kt[..., 0] * e
        self.dr += Kt[..., 1] * e
        self.Pt = self.Pt - np.einsum("rni,rnj->rnij", Kt, np.einsum("rni,rnij->rnj", Ct, self.Pt))
        self.s = self.s - K * Hz * self.s

    def soc(self):
        return self.mean.x[:, :1] + self.dz

    @property
    def Q(self):
        return 1.0 / (1.0 / self.mean.Q[:, :1] + self.dq)

    def state(self):
        return dict(z=self.soc().copy(), Q=self.Q.copy())
