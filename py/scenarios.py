"""Load scenarios and cell-to-cell variation for the virtual LFP pack (experiment design 3.1).

Drive-current shapes (positive = discharge, in C-rate) come from public drive-cycle tests of other cells:
- test pool: Samsung 30T (Mendeley, 25 degC) UDDS, HWFET, LA92, US06, Mixed1-4
- tuning pool: Samsung 30T Mixed5-8 and the UCCS A123 DYN_20 script1 profile
They are only load shapes; none of them is evaluation data. Each shape is resampled to 1 s and scaled so that its mean
discharge C-rate matches the scenario, with peaks clipped (5C discharge, 2C regeneration).

Loads (3 days each):
- 'deep': drive until the pack discharge cut-off, rest, full CC-CV charge, rest; repeated (frequent end events).
- 'mid': two trips a day keeping the pack in mid SOC, a daily partial CC charge stopped by charge count (no end
  event), and one full CC-CV charge at the end of day 3 (rare end events).

Cell-to-cell spread levels (capacity CV / resistance CV / initial-SOC SD):
- small 0.7 % / 3 % / 1 %  (capacity: fresh LFP cells of CellToPack ESSL1/ESSL2, 0.56 % and 0.82 %)
- medium 2 % / 8 % / 3 %
- large 5 % / 15 % / 5 %   (capacity: the unmatched aged 5S1P module reaches about 5 %)
Resistance spreads are literature-level assumptions (stated as such).
"""
import glob
import os

import numpy as np
import scipy.io as sio

SPREAD = {"small": (0.007, 0.03, 0.01), "medium": (0.02, 0.08, 0.03), "large": (0.05, 0.15, 0.05)}
D30T = r"E:\driving_profiles\Mendeley_Samsung_30T"
TEST_CYCLES = ["UDDS", "HWFET", "LA92", "US06", "Mixed1", "Mixed2", "Mixed3", "Mixed4"]
TUNE_CYCLES = ["Mixed5", "Mixed6", "Mixed7", "Mixed8"]


def _load_30t(name, q_nom=3.0):
    f = [p for p in glob.glob(os.path.join(D30T, "**", "25degC", f"*_{name}_25degC_*.mat"), recursive=True)][0]
    s = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["meas"]
    t, I = np.asarray(s.Time, float), -np.asarray(s.Current, float) / q_nom        # C-rate, discharge positive
    tt = np.arange(0, t[-1] - t[0], 1.0)
    return np.interp(tt, t - t[0], I)


def _load_uccs_dyn():
    m = sio.loadmat(r"D:\VirtualBMS\data\uccs\A002_DYN_20_P25.mat", squeeze_me=True, struct_as_record=False)["DYNData"]
    s = m.script1
    t, I = np.asarray(s.time, float), np.asarray(s.current, float) / 2.5
    keep = np.r_[True, np.diff(t) > 0]
    t, I = t[keep], I[keep]
    k = np.abs(I) > 1e-3
    t, I = t[np.argmax(k):], I[np.argmax(k):]
    tt = np.arange(0, t[-1] - t[0], 1.0)
    return np.interp(tt, t - t[0], I)


def drive_pool(split):
    if split == "test":
        return {n: _load_30t(n) for n in TEST_CYCLES}
    return {**{n: _load_30t(n) for n in TUNE_CYCLES}, "UCCS_DYN": _load_uccs_dyn()}


def shape(c, mean_c):
    """Scale a C-rate profile to a target mean discharge C-rate, clip peaks."""
    m = c[c > 0].mean() if (c > 0).any() else 1.0
    return np.clip(c * mean_c / m, -2.0, 5.0)


def sample_cells(n, level, soc_mean, rng):
    cq, cr, cs = SPREAD[level]
    q = 1.0 + cq * rng.standard_normal(n)
    r = np.exp(cr * rng.standard_normal(n))
    soc = np.clip(soc_mean + cs * rng.standard_normal(n), 0.05, 0.98)
    return q, r, soc


def trip(pool, rng, minutes, mean_c):
    """Concatenate random drive-cycle pieces to the requested length (1 s samples, C-rate)."""
    names = list(pool)
    out, need = [], int(minutes * 60)
    while sum(len(x) for x in out) < need:
        c = pool[names[rng.integers(len(names))]]
        a = int(rng.integers(0, max(1, len(c) - 600)))
        out.append(c[a:a + int(rng.integers(600, 1800))])
    return shape(np.concatenate(out)[:need], mean_c)
