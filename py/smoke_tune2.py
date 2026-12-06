"""Smoke check for tune2 (tuning packs only): z_floor = 0 must reproduce the first tuning exactly; new keys run."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune as T, tune2 as T2

P = T.packs()
pi = 0
name = os.path.basename(P[pi])
old = [json.loads(l) for l in open(r"D:\VirtualBMS\results\tuning\raw.jsonl")]
ref = [r for r in old if r["method"] == "proposed" and r["pack"] == name and r["cfg"] == dict(sig_v=0.01, sig_vt=0.3, p0_g=0.005)][0]
new = T.work(("proposed", 0, dict(sig_v=0.01, sig_iproc=0.02, sig_vt=0.3, p0_g=0.005, z_floor=0.0), pi, P[pi]))
print("identical:", np.allclose(ref["soc_rmse"], new["soc_rmse"], rtol=0, atol=1e-12), np.allclose(ref["q_err"], new["q_err"], rtol=0, atol=1e-12))
for m, ci in (("proposed", 40), ("tang", 20), ("meandiff", 7), ("accurate_zero", 7)):
    cfg = T2.configs(m)[ci]
    r = T.work((m, ci, cfg, pi, P[pi]))
    print(m, cfg, f"SOC {np.median(r['soc_rmse']):.2f} Q {np.median(r['q_err']):.2f} {r['sec']:.0f}s")
print({m: len(T2.configs(m)) for m in T2.METHODS}, sum(len(T2.configs(m)) for m in T2.METHODS) * len(P), "jobs")
