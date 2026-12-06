"""CVD check of the figure palette (node is not installed, so the dataviz validator is reimplemented here):
Machado 2009 full-severity simulation in linear RGB, OKLab distance x100 for every pair, normal and simulated."""
import itertools
import sys

import numpy as np

PAL = dict(zeroing="#E69F00", common="#0072B2", combination="#009E73", shared="#D55E00", independent="#555555")
M = dict(protan=[[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
         deutan=[[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
         tritan=[[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])


def lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    rgb = np.clip(rgb, 0, 1)
    l = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]]) @ rgb)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ l


worst = {}
for a, b in itertools.combinations(PAL, 2):
    for vis in ["normal"] + list(M):
        f = (lambda x: x) if vis == "normal" else (lambda x, m=np.array(M[vis]): m @ x)
        d = 100 * np.linalg.norm(oklab(f(lin(PAL[a]))) - oklab(f(lin(PAL[b]))))
        worst[(a, b, vis)] = d
bad = [(k, v) for k, v in worst.items() if (k[2] == "normal" and v < 15) or (k[2] != "normal" and v < 8)]
for k, v in sorted(worst.items(), key=lambda kv: kv[1])[:8]:
    print(f"{k[0]:12s} {k[1]:12s} {k[2]:7s} dE {v:5.1f}")
print("FAIL" if bad else "PASS", bad)
sys.exit(1 if bad else 0)
