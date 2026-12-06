import sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\VirtualBMS\py")
import plant as P, pack_sim as S
rng = np.random.default_rng(1)
cells = [P.Cell(soc0=0.6 + 0.02 * rng.standard_normal(), h0=-1.0, qscale=1 + 0.02 * rng.standard_normal(), rscale=1 + 0.1 * rng.standard_normal()) for _ in range(4)]
pk = S.PackSim(cells, balancing="passive")
t0 = time.time()
I = np.tile(np.r_[np.full(120, 2.0), np.full(60, -1.0), np.full(120, 4.0)], 30)    # 2.5 h synthetic drive
hit = pk.drive(I); a = time.time() - t0
pk.rest(1800); b = time.time() - t0
pk.charge(c_rate=0.5); c = time.time() - t0
r = pk.result()
print(f"drive {a:.1f}s (cutoff {hit}), rest {b-a:.1f}s, charge {c-b:.1f}s; samples {len(r['t'])}, t end {r['t'][-1]/3600:.2f} h")
print("events", r["events"])
print("z end", np.round(r["z"][:, -1], 4), "V end", np.round(r["V"][:, -1], 4), "Q", np.round(r["Q"], 3))
print("z continuity check (max jump between samples):", round(float(np.abs(np.diff(r["z"], axis=1)).max()), 5))
cv = r["phase"] == "charge_cv"
print("CV steps", int(cv.sum()), "Vmax during CV min/max", round(float(r["V"][:, cv].max(0).min()), 4), round(float(r["V"][:, cv].max(0).max()), 4), "I first/last", np.round(r["I"][cv][[0, -1]], 3), "balancing on-steps per cell", (r["B"][:, cv] > 0).sum(1))
