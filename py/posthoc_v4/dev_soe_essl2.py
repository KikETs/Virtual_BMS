"""Development check (ESSL2 fitting cycles 4-13 only): at the start of each discharge, compare the 'none' estimator
SOC with the BMS SOC column, then simulate the estimator's cell models open loop with the recorded current and compare
the model pack voltage with the recorded pack voltage along the discharge."""
import json, sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import real_soe as RS, real_eval as RE, real_data as RD, decisions as DC

cfg = json.load(open(RS.SETS["r1"]))["none"]["cfg"]
if "t3" in sys.argv:
    cfg = json.load(open(r"D:\VirtualBMS\results\tuning3\selected_r2.json"))["accurate"]["cfg"]
bank = RE.Bank("essl2"); Cn = bank.Qnom
cyc = [c for c in RD.load_essl2() if 4 <= c["cycle"] <= 13]
R, N = len(RE.RUNS), 15
seeds = [[RE.BASES[0], RE.DS_ID["essl2"], 0, 0, lv, 0 if sg > 0 else 1] for lv, sg in RE.RUNS]
z0, _ = RE.init_errors(np.full(N, cyc[0]["soc"][0]), seeds)
if "noinit" in sys.argv:
    z0 = np.full((R, N), cyc[0]["soc"][0])
f = RE.make_filter(bank, "accurate", R, z0, np.full((R, N), Cn), cfg)
for c in cyc:
    tg, Ig, Vg = RE.prep("essl2", c["t"], c["I"], c["V"])
    cut, top = RE.detect_events("essl2", c["t"], c["I"], c["V"], tg)
    ia = RE.measured(Ig, Cn)
    (a, b), = RS.segments_essl2(c)
    ka = int(np.searchsorted(tg, c["t"][a])); kb = int(np.searchsorted(tg, c["t"][b], side="right")) - 1
    def on_step(k):
        if k != ka:
            return
        st = DC.state(f)
        s = {kk: (np.array(v, float, copy=True) if kk not in ("T", "rmap") else v) for kk, v in st.items()}
        out = []
        for j in range(ka + 1, kb + 1):
            dt = tg[j] - tg[j - 1]
            V = DC._v_after(s, np.full(s["z"].shape, Ig[j]), dt)
            RS.advance(s, Ig[j], dt)
            out.append((tg[j] - tg[ka], V[0].sum(), Vg[:, j].sum(), V[0].min(), Vg[:, j].min()))
        o = np.array(out)
        print(f"cycle {c['cycle']}: SOC column {c['soc'][a]:.3f} | filter SOC mean {st['z'][0].mean():.3f} min {st['z'][0].min():.3f} "
              f"| Q mean {st['Q'][0].mean():.1f} Ah | R0d mean {st['R0d'][0].mean() * 1e3:.2f} mOhm")
        for frac in (0.1, 0.5, 0.8, 0.9, 0.95, 1.0):
            i = min(int(frac * len(o)) - 1, len(o) - 1)
            print(f"   {o[i, 0] / 3600:.2f} h  pack V model {o[i, 1]:.2f} rec {o[i, 2]:.2f} | min cell model {o[i, 3]:.3f} rec {o[i, 4]:.3f}")
    RE.run_sequence(f, tg, ia, Vg, cut, top, on_step)
