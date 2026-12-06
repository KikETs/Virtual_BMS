"""LFP virtual cell: PyBaMM SPMe + Prada2013 (A123 26650) + one-state hysteresis, fitted to UCCS A123 (cell A002).

Positive lithiation (discharge) and delithiation (charge) OCP branches are built from the measured 25 degC C/30
discharge and charge curves by adding the Prada2013 negative OCP at the matching stoichiometry.
Sign convention inside this module: current > 0 is discharge (PyBaMM).
"""
import json
import os
import warnings

import numpy as np
import pybamm
import scipy.io as sio

warnings.filterwarnings("ignore")
pybamm.set_logging_level("ERROR")

DATA = os.environ.get("UCCS_DATA", r"D:\VirtualBMS\data\uccs")
F = 96485.33212
REFIT = int(os.environ.get("LFP_REFIT", "2"))   # confirmed plant = refit 2 (supplements 4, 7, 9); other values only reproduce the trials   # 0 first fit, 1 refit 1, 2 refit 2 (suppl. 3), 3 structure 3 (suppl. 5), 4 OCV cliff (suppl. 6)
R_C30 = 0.015             # Ohm, rough ohmic term removed from the C/30 branches (REFIT < 2)


def c30_cv(temp="P25"):
    """Plett-style processing of the OCV test (REFIT >= 2). SOC is defined by the CV-limited capacity
    Q = dis(1) + dis(2) - eta * (chg(1) + chg(2)), with the coulombic efficiency eta from all four scripts.
    The discharge curve covers SOC [1 - dis1/Q, 1] and the charge curve [0, eta * chg3 / Q]; outside they are NaN.
    Ohmic corrections follow Plett: R = min(jump at the start, 2 x jump at the end) / I."""
    m = sio.loadmat(os.path.join(DATA, f"A002_OCV_{temp}.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    S = [m.script1, m.script2, m.script3, m.script4]
    dis = [float(s.disAh[-1]) for s in S]
    chg = [float(s.chgAh[-1]) for s in S]
    eta = sum(dis) / sum(chg)
    Q = dis[0] + dis[1] - eta * (chg[0] + chg[1])
    s1, s3 = S[0], S[2]
    a = np.where(s1.step == 2)[0]
    Id = float(np.median(-s1.current[a]))
    Rd = min((s1.voltage[a[0] - 1] - s1.voltage[a[0]]) / Id, 2 * (s1.voltage[a[-1] + 1] - s1.voltage[a[-1]]) / Id)
    b = np.where(s3.step == 2)[0]
    Ic = float(np.median(s3.current[b]))
    Rc = min((s3.voltage[b[0]] - s3.voltage[b[0] - 1]) / Ic, 2 * (s3.voltage[b[-1]] - s3.voltage[b[-1] + 1]) / Ic)
    zd = 1 - (s1.disAh[a] - s1.disAh[a][0]) / Q
    zc = eta * (s3.chgAh[b] - s3.chgAh[b][0]) / Q
    grid = np.linspace(0, 1, 401)
    Vd = np.interp(grid, zd[::-1], s1.voltage[a][::-1], left=np.nan, right=np.nan)
    Vc = np.interp(grid, zc, s3.voltage[b], left=np.nan, right=np.nan)
    return dict(grid=grid, Vd=Vd, Vc=Vc, Id=Id, Ic=Ic, Q=Q, eta=eta, Rd=float(Rd), Rc=float(Rc), zd_end=float(zd[-1]), zc_end=float(zc[-1]))


Q_TARGET = c30_cv()["Q"] if REFIT >= 2 else 2.578   # Ah


def c30_branches(temp="P25"):
    """Measured C/30 branches on an SOC grid (SOC = own-branch charge fraction)."""
    m = sio.loadmat(os.path.join(DATA, f"A002_OCV_{temp}.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    s1, s3 = m.script1, m.script3
    k = s1.current < -0.05
    ah = s1.disAh[k] - s1.disAh[k][0]
    zd, vd, Id = 1 - ah / ah[-1], s1.voltage[k], float(np.median(-s1.current[k]))
    k3 = s3.current > 0.05
    ah3 = s3.chgAh[k3] - s3.chgAh[k3][0]
    zc, vc, Ic = ah3 / ah3[-1], s3.voltage[k3], float(np.median(s3.current[k3]))
    grid = np.linspace(0, 1, 401)
    return grid, np.interp(grid, zd[::-1], vd[::-1]), np.interp(grid, zc, vc), Id, Ic, float(ah[-1]), float(ah3[-1])


def base_values():
    pv = pybamm.ParameterValues("Prada2013")
    x0, x100, y100, y0 = [float(v) for v in pybamm.lithium_ion.get_min_max_stoichiometries(pv)]
    A = pv["Electrode height [m]"] * pv["Electrode width [m]"]
    q_win = F * pv["Positive electrode active material volume fraction"] * pv["Positive electrode thickness [m]"] * A \
        * pv["Maximum concentration in positive electrode [mol.m-3]"] * (y0 - y100) / 3600
    pv["Electrode height [m]"] = pv["Electrode height [m]"] * Q_TARGET / q_win
    pv["Nominal cell capacity [A.h]"] = Q_TARGET
    # Graphite window re-aligned to the UCCS C/30 curves (review fix 2026-12-02): with the Prada window the derived
    # positive OCP falls and rises by 570 mV in total over SOC 5-95 %; x0 = 0.15, x100 = 0.80 (span >= 0.65 imposed)
    # reduces this to 41 mV. The negative active-material fraction is rescaled so that the graphite window holds the
    # same charge as the positive window.
    x0, x100 = X_WINDOW
    A = pv["Electrode height [m]"] * pv["Electrode width [m]"]
    qn = F * pv["Negative electrode thickness [m]"] * A * pv["Maximum concentration in negative electrode [mol.m-3]"] * (x100 - x0) / 3600
    pv["Negative electrode active material volume fraction"] = Q_TARGET / qn
    if (REFIT >= 5 or QSCALE_ON) and QSCALE != 1.0:
        # Structure 5 (supplement 8): the UCCS tests differ by 1-3 % in CV-to-CV capacity, so each simulation uses
        # the capacity of the test it is compared with (electrode area scaled; both electrode windows keep their charge).
        pv["Electrode height [m]"] = pv["Electrode height [m]"] * QSCALE
        pv["Nominal cell capacity [A.h]"] = Q_TARGET * QSCALE
    if REFIT == 3 and Y0 is not None:
        # Model structure 3 (supplement 5): the positive window is shifted (same width, so the same charge) so that
        # LFP is nearly saturated at 0 % SOC, as in real cells; Prada2013 leaves it at y = 0.70.
        span = y0 - y100
        y0 = Y0
        y100 = y0 - span
    return pv, (x0, x100, y100, y0)


Y0 = None      # set per simulation from theta["y0"] (REFIT == 3)
CLIFF = None   # set per simulation from theta["cliff"] (REFIT >= 4), volts of positive OCP per 1 % SOC below 0 %
QSCALE = 1.0   # set per simulation (REFIT >= 5): capacity of the compared test / Q_TARGET
QSCALE_ON = os.environ.get("LFP_QSCALE_ON", "0") == "1"   # lets older versions (e.g. refit 2) use test capacities for comparison


def test_capacity(dyn_name, eta=0.9979):
    """CV-to-CV capacity of a UCCS DYN test from its script3 (charge from the CV-defined 0 % to the CV-defined 100 %)."""
    m = sio.loadmat(os.path.join(DATA, dyn_name), squeeze_me=True, struct_as_record=False)["DYNData"]
    s3 = m.script3
    return eta * float(s3.chgAh[-1]) - float(s3.disAh[-1])


X_WINDOW = (0.15, 0.80)


def _nonincreasing(u):
    """Least-squares projection onto non-increasing sequences (pool adjacent violators)."""
    v = -np.asarray(u, float)
    vals, wts, lens = [], [], []
    for x in v:
        vals.append(x); wts.append(1.0); lens.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2], lens[-2] = w, lens[-2] + lens[-1]
            vals.pop(); wts.pop(); lens.pop()
    return -np.repeat(vals, lens)


def branch_ocps(pv, win):
    x0, x100, y100, y0 = win
    grid, Vd, Vc, Id, Ic, _, _ = c30_branches("P25")
    Un_f = pv["Negative electrode OCP [V]"]
    Up_f = pv["Positive electrode OCP [V]"]
    x = x0 + grid * (x100 - x0)
    y = y0 + grid * (y100 - y0)
    Un = np.array([float(Un_f(pybamm.Scalar(v)).evaluate()) for v in x])
    if REFIT >= 2:
        return _branch_ocps_cv(pv, win, grid, Un, x, y)
    up_lith = Vd + Un + Id * R_C30           # discharge: V = Up - Un - I R
    up_delith = Vc + Un - Ic * R_C30         # charge
    # Each measured C/30 branch starts from the opposite hysteresis state (discharge starts after a full charge,
    # charge starts after a full discharge), so its first part is the transition, not the branch. Replace the top
    # 10 % of the discharge branch and the bottom 10 % of the charge branch by the other branch shifted by the gap
    # measured just inside (review fix 2026-12-02).
    top, nxt = grid >= 0.9, (grid >= 0.8) & (grid < 0.9)
    up_lith[top] = up_delith[top] - np.median(up_delith[nxt] - up_lith[nxt])
    bot, nxt = grid <= 0.1, (grid > 0.1) & (grid <= 0.2)
    gap_low = np.median(up_delith[nxt] - up_lith[nxt])
    if REFIT >= 1:
        # Refit 1 (check (na) failed at the bottom of the charge branch): the C/30 discharge curve near 0 % carries
        # up to about 0.4 V of diffusion polarisation (it ends at the 2.0 V cut-off, while the rested cell at 0 %
        # starts the next charge at 2.43 V). Near the bottom the lithiation branch is therefore taken as the upper
        # envelope of the discharge curve and the start of the charge curve shifted down by the branch gap.
        up_lith[bot] = np.maximum(up_lith[bot], up_delith[bot] - gap_low)
    up_delith[bot] = up_lith[bot] + gap_low
    # extend outside the window with the Prada positive OCP shape, offset to join continuously
    yy = np.r_[np.linspace(1e-4, y100, 20)[:-1], y[::-1], np.linspace(y0, 0.9999, 40)[1:]]
    def extend(up):
        u = up[::-1]
        lo = np.array([float(Up_f(pybamm.Scalar(v)).evaluate()) for v in np.linspace(1e-4, y100, 20)[:-1]])
        hi = np.array([float(Up_f(pybamm.Scalar(v)).evaluate()) for v in np.linspace(y0, 0.9999, 40)[1:]])
        lo += u[0] - float(Up_f(pybamm.Scalar(y100)).evaluate())
        hi += u[-1] - float(Up_f(pybamm.Scalar(y0)).evaluate())
        return np.r_[lo, u, hi]
    UL, UD = extend(up_lith), extend(up_delith)
    o = np.argsort(yy)
    yy, UL, UD = yy[o], UL[o], UD[o]
    keep = np.r_[True, np.diff(yy) > 1e-9]
    yy, UL, UD = yy[keep], UL[keep], UD[keep]
    # Measured full-cell voltage + Prada graphite OCP gives small non-monotonic wiggles (graphite staging features of
    # the Prada set do not line up with the real cell). A positive-electrode OCP must fall as lithiation rises, so
    # project each branch onto non-increasing functions of y (review fix 2026-12-02).
    UL, UD = _nonincreasing(UL), _nonincreasing(UD)
    return (lambda sto: pybamm.Interpolant(yy, UL, sto, name="U_p_lith", interpolator="linear"),
            lambda sto: pybamm.Interpolant(yy, UD, sto, name="U_p_delith", interpolator="linear"))


def _branch_ocps_cv(pv, win, grid, Un, x, y):
    """Refit 2 (supplement 3): branches from the Plett-style processed OCV test on the CV-defined SOC axis."""
    c = c30_cv("P25")
    assert np.allclose(c["grid"], grid)
    vl = c["Vd"] + c["Id"] * c["Rd"]          # lithiation (discharge) branch, NaN below zd_end
    vd = c["Vc"] - c["Ic"] * c["Rc"]          # delithiation (charge) branch, NaN above zc_end
    # top: delith above the end of the C/30 charge is held at its last value (the cell then sits in CV at 3.6 V)
    last = np.where(np.isfinite(vd))[0][-1]
    vd[last + 1:] = vd[last]
    hi = (grid >= 0.8) & (grid < 0.9)
    lo = (grid > 0.1) & (grid <= 0.2)
    gap_hi = np.nanmedian(vd[hi] - vl[hi])
    gap_lo = np.nanmedian(vd[lo] - vl[lo])
    top, bot = grid >= 0.9, grid <= 0.1
    vl_raw, vd_raw = vl.copy(), vd.copy()
    vl[top] = vd[top] - gap_hi                                   # discharge starts in the charge state: transition
    env = vd[bot] - gap_lo                                       # charge starts in the discharge state
    vl[bot] = np.where(np.isfinite(vl[bot]), np.maximum(vl[bot], env), env)   # C/30 discharge end carries diffusion polarisation
    if REFIT >= 5:
        # Structure 5 (supplement 8): in the bottom 5 % use Plett's average of the corrected discharge and charge
        # curves as the OCV, and put the branches half a gap below and above it (the upper envelope placed the OCV
        # too high, so the cell never reached the cut-off near 0 %).
        b5 = (grid <= 0.05) & np.isfinite(vl_raw) & np.isfinite(vd_raw)
        avg = 0.5 * (vl_raw[b5] + vd_raw[b5])
        vl[b5] = avg - 0.5 * gap_lo
        below = grid < grid[b5].min()                            # below the end of the C/30 discharge curve
        vl[below] = vl[b5][0] - (vd_raw[b5][0] - vd_raw[below])  # follow the charge curve's shape downwards
    vd[bot] = vl[bot] + gap_lo
    assert np.all(np.isfinite(vl)) and np.all(np.isfinite(vd))
    up_lith, up_delith = vl + Un, vd + Un
    return _assemble_branches(pv, win, y, up_lith, up_delith)


def _assemble_branches(pv, win, y, up_lith, up_delith):
    x0, x100, y100, y0 = win
    Up_f = pv["Positive electrode OCP [V]"]
    yy = np.r_[np.linspace(1e-4, y100, 20)[:-1], y[::-1], np.linspace(y0, 0.9999, 40)[1:]]
    lo_y, hi_y = np.linspace(1e-4, y100, 20)[:-1], np.linspace(y0, 0.9999, 40)[1:]
    up = lambda v: float(np.ravel(Up_f(pybamm.Scalar(v)).evaluate())[0])
    lo_u, hi_u = np.array([up(v) for v in lo_y]), np.array([up(v) for v in hi_y])
    if REFIT >= 4 and CLIFF is not None:
        # Structure 4 (supplement 6): below 0 % SOC (y > y0) the positive OCP falls linearly by CLIFF volts per 1 %
        # of SOC, floored at 1.0 V, instead of continuing the flat Prada plateau (which gave no OCV cliff at 0 %).
        dz = (hi_y - y0) / (y0 - y100)              # SOC distance below 0 %
        def extend(u_branch):
            u = u_branch[::-1]
            return np.r_[lo_u + u[0] - up(y100), u, np.maximum(u[-1] - CLIFF * dz / 0.01, 1.0)]
    else:
        def extend(u_branch):
            u = u_branch[::-1]
            return np.r_[lo_u + u[0] - up(y100), u, hi_u + u[-1] - up(y0)]
    UL, UD = extend(up_lith), extend(up_delith)
    o = np.argsort(yy)
    yy, UL, UD = yy[o], UL[o], UD[o]
    keep = np.r_[True, np.diff(yy) > 1e-9]
    yy, UL, UD = yy[keep], _nonincreasing(UL[keep]), _nonincreasing(UD[keep])
    return (lambda sto: pybamm.Interpolant(yy, UL, sto, name="U_p_lith", interpolator="linear"),
            lambda sto: pybamm.Interpolant(yy, UD, sto, name="U_p_delith", interpolator="linear"))


def make_values(theta, soc0=1.0, h0=1.0, T_c=25.0, qscale=1.0):
    """theta: dict with keys Rc [Ohm], kn, kp (exchange-current scales), Dn, Dp (diffusivity scales), g_lith, g_delith;
    with REFIT >= 3 also y0 (positive stoichiometry at 0 % SOC) and beta (positive diffusivity falls as (1 - y)^beta)."""
    global Y0, CLIFF, QSCALE
    Y0 = theta.get("y0") if REFIT == 3 else None
    CLIFF = theta.get("cliff") if REFIT >= 4 else None
    QSCALE = float(qscale) if (REFIT >= 5 or QSCALE_ON) else 1.0
    pv, win = base_values()
    x0, x100, y100, y0 = win
    lith, delith = branch_ocps(pv, win)
    pv.update({
        "Positive electrode lithiation OCP [V]": lith,
        "Positive electrode delithiation OCP [V]": delith,
        "Positive particle lithiation hysteresis decay rate": theta["g_lith"],
        "Positive particle delithiation hysteresis decay rate": theta["g_delith"],
        "Initial hysteresis state in positive electrode": h0,
        "Contact resistance [Ohm]": theta["Rc"],
        "Lower voltage cut-off [V]": 1.5,
        "Upper voltage cut-off [V]": 4.0,
        "Ambient temperature [K]": 273.15 + T_c,
        "Initial temperature [K]": 273.15 + T_c,
        "Initial concentration in negative electrode [mol.m-3]": (x0 + soc0 * (x100 - x0)) * pv["Maximum concentration in negative electrode [mol.m-3]"],
        "Initial concentration in positive electrode [mol.m-3]": (y0 + soc0 * (y100 - y0)) * pv["Maximum concentration in positive electrode [mol.m-3]"],
    }, check_already_exists=False)
    for dom, key in (("Negative", "kn"), ("Positive", "kp")):
        f0 = pv[f"{dom} electrode exchange-current density [A.m-2]"]
        pv[f"{dom} electrode exchange-current density [A.m-2]"] = (lambda f, s: (lambda ce, cs, cmax, T: s * f(ce, cs, cmax, T)))(f0, theta[key])
    for dom, key in (("Negative", "Dn"), ("Positive", "Dp")):
        d0 = pv[f"{dom} particle diffusivity [m2.s-1]"]
        pv[f"{dom} particle diffusivity [m2.s-1]"] = (lambda f, s: (lambda sto, T: s * f(sto, T)) if callable(f) else s * f)(d0, theta[key])
    if REFIT == 3 and "beta" in theta:
        d1 = pv["Positive particle diffusivity [m2.s-1]"]
        b = theta["beta"]
        pv["Positive particle diffusivity [m2.s-1]"] = (lambda f: (lambda sto, T: f(sto, T) * pybamm.maximum(1 - sto, 1e-3) ** b) if callable(f)
                                                        else (lambda sto, T: f * pybamm.maximum(1 - sto, 1e-3) ** b))(d1)
    return pv


MODEL_OPTIONS = {"open-circuit potential": ("single", "one-state hysteresis"), "contact resistance": "true"}


def simulate(theta, t, I, soc0=1.0, h0=1.0, T_c=25.0, qscale=1.0):
    """Voltage response to a current profile (I > 0 discharge). Returns V on t (nan after an early stop)."""
    model = pybamm.lithium_ion.SPMe(MODEL_OPTIONS)
    pv = make_values(theta, soc0, h0, T_c, qscale)
    pv["Current function [A]"] = pybamm.Interpolant(t - t[0], I, pybamm.t, interpolator="linear")
    sim = pybamm.Simulation(model, parameter_values=pv, solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8))
    sol = sim.solve(t_eval=t - t[0], t_interp=t - t[0])
    V = np.full(len(t), np.nan)
    v = sol["Voltage [V]"].entries
    V[:len(v)] = v
    return V


THETA0 = dict(Rc=0.010, kn=1.0, kp=1.0, Dn=1.0, Dp=1.0, g_lith=50.0, g_delith=50.0)


def dyn_script(name, script="script1"):
    m = sio.loadmat(os.path.join(DATA, name), squeeze_me=True, struct_as_record=False)["DYNData"]
    s = getattr(m, script)
    t, I, V = np.asarray(s.time, float), np.asarray(s.current, float), np.asarray(s.voltage, float)
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], I[keep], V[keep]


if __name__ == "__main__":
    import time
    t, I, V = dyn_script("A002_DYN_20_P25.mat")
    t0 = time.time()
    Vs = simulate(THETA0, t, I)
    ok = np.isfinite(Vs)
    print(f"DYN_20_P25 script1: {len(t)} pts, solve {time.time() - t0:.1f} s, valid {ok.mean():.3f}, RMSE {np.sqrt(np.nanmean((Vs - V) ** 2)) * 1000:.1f} mV")
