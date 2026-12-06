"""Loaders for the converted real datasets (npz from real_convert.py). Current > 0 = discharge.
Each loader returns segments as dicts: t [s], I [A], V (N, T) [V], plus truth fields where they exist.
No estimation here.
"""
import glob
import json
import os

import numpy as np

D = r"D:\VirtualBMS\data\real"
INFO = {
    "5s1p":  dict(N=5,  Qnom=2.0,   vmin=3.2,  vmax=4.2,  hyst=False),
    "elerix": dict(N=5, Qnom=50.0,  vmin=2.5,  vmax=3.65, hyst=True),
    "essl2": dict(N=15, Qnom=105.0, vmin=2.5,  vmax=3.65, hyst=True),
}
CAP_5S1P = None


def _npz(path):
    d = np.load(path, allow_pickle=False)
    out = {}
    for k in d.files:
        try:
            out[k] = d[k]
        except ValueError:                    # object arrays (e.g. 5S1P level labels) are not needed
            pass
    if "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    return out


def dedupe(t, *arrs):
    """Keep strictly increasing time (drop repeated time stamps, keep the last sample of each)."""
    keep = np.r_[np.diff(t) > 0, True]
    return (t[keep],) + tuple(a[..., keep] for a in arrs)


# ---------------------------------------------------------------- 5S1P
def capacities_5s1p():
    rows = [l.strip().split(",") for l in open(os.path.join(r"E:\driving_profiles\Zenodo_5S1P_RandomWalk_24106127",
                                                             "measured_capacities.csv"), encoding="utf-8-sig")][1:]
    return np.array([[float(x) for x in r[1:]] for r in rows if r and r[0]]) / 1000.0        # (13, 5) Ah


def order_5s1p():
    """Chronological order: RW stage 01 parts, then for k = 2..11: REF k Disc, REF k Char, RW stage k parts; REF 12."""
    names = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D, "5s1p", "*.npz"))]
    out = sorted(n for n in names if n.startswith("RW_01_"))
    for k in range(2, 13):
        out += [f"REF_{k:02d}_Disc", f"REF_{k:02d}_Char"]
        out += sorted(n for n in names if n.startswith(f"RW_{k:02d}_"))
    return [n for n in out if n in names]


def load_5s1p(name):
    d = _npz(os.path.join(D, "5s1p", name + ".npz"))
    t, I, V, T = dedupe(d["t"], d["I"], d["V"], d["T"])
    return dict(name=name, t=t - t[0], I=I, V=V, T=T, kind=name.split("_")[0])


# ---------------------------------------------------------------- ELERIX
def elerix_files():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D, "elerix", "*.npz")))


def load_elerix(key):
    """key: substring of the folder name, e.g. 'complete1C', 'SoC70_30', 'WLTC', 'discharge_To_SoC70'."""
    names = [n for n in elerix_files() if key in n]
    assert len(names) == 1, (key, names)
    d = _npz(os.path.join(D, "elerix", names[0] + ".npz"))
    t, I, V, step = dedupe(d["t"], d["I"], d["V"], d["step"])
    return dict(name=names[0], t=t - t[0], I=I, V=V, step=step)


# ---------------------------------------------------------------- ESSL2
def load_essl2():
    d = _npz(os.path.join(D, "essl2", "pack2.npz"))
    cyc = []
    for c in np.unique(d["cycle"]):
        m = d["cycle"] == c
        t, I, V, soc, soh = dedupe(d["t"][m], d["I"][m], d["V"][:, m], d["soc"][m], d["soh"][m])
        ok = np.all(np.isfinite(V), axis=0)
        cyc.append(dict(cycle=int(c), t=t[ok] - t[ok][0], I=I[ok], V=V[:, ok], soc=soc[ok], soh=float(soh[0])))
    return cyc
