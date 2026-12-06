"""Structure check for the real-data SOE evaluation (no estimator): discharge segments that end at the lower limit,
their current profile, end voltages and recorded energy. ESSL2 cycles 14+, 5S1P reference discharges 02-12."""
import sys
import numpy as np
sys.path.insert(0, r"D:\VirtualBMS\py")
import real_data as RD

# 5S1P reference discharges
for k in range(2, 13):
    s = RD.load_5s1p(f"REF_{k:02d}_Disc")
    t, I, V = s["t"], s["I"], s["V"]
    on = np.where(I > 0.05 * 2.0)[0]
    a, b = on[0], on[-1]
    E = np.trapezoid(I[a:b + 1] * V[:, a:b + 1].sum(0), t[a:b + 1]) / 3600
    print(f"5S1P REF{k:02d}: {len(t)} samples, dis {t[b] - t[a]:.0f} s, I mean {I[a:b+1].mean():.3f} sd {I[a:b+1].std():.3f} A, "
          f"min cell V end {V[:, b].min():.3f} (cell {V[:, b].argmin()}), Q {np.trapezoid(I[a:b+1], t[a:b+1]) / 3600:.3f} Ah, E {E:.2f} Wh, "
          f"dt median {np.median(np.diff(t)):.1f} s")
# ESSL2
cyc = [c for c in RD.load_essl2() if c["cycle"] >= 14]
ends, dur, imean, isd, vend, Es, socend, socstart = [], [], [], [], [], [], [], []
for c in cyc:
    t, I, V = c["t"], c["I"], c["V"]
    mask = I > 0.05 * 105
    k = 0; n = len(mask)
    while k < n:
        if not mask[k]:
            k += 1; continue
        a = k
        while k < n and mask[k]:
            k += 1
        b = k - 1
        if t[b] - t[a] >= 3600:
            dur.append(t[b] - t[a]); imean.append(I[a:b + 1].mean()); isd.append(I[a:b + 1].std())
            vend.append(V[:, b].min()); Es.append(np.trapezoid(I[a:b + 1] * V[:, a:b + 1].sum(0), t[a:b + 1]) / 3600)
            socend.append(c["soc"][b]); socstart.append(c["soc"][a])
pc = lambda x: np.round(np.percentile(x, [0, 5, 50, 95, 100]), 3)
print(f"ESSL2: {len(cyc)} cycles, {len(dur)} long discharges")
print(" duration h", pc(np.array(dur) / 3600)); print(" I mean A", pc(imean)); print(" I sd A", pc(isd))
print(" min cell V at end", pc(vend)); print(" energy kWh", pc(np.array(Es) / 1000))
print(" SOC column start", pc(socstart), "end", pc(socend))
c = cyc[0]; print(" cycle 14 sample dt median", np.median(np.diff(c["t"])), "I unique sample", np.round(c["I"][::200], 1))
