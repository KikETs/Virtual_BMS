"""Shared helpers for the paper figures (run with C:\\Python\\python.exe, which has matplotlib).
Pack value and condition ratio follow the registered verdict scripts exactly (verdict_v3.py, verdict_mm.py):
pack value = mean over the 3 starts of (mean over the 2 offset signs) per level; condition ratio = median over packs."""
import json
from collections import defaultdict

import matplotlib as mpl
import numpy as np

# Colour = entity, same in every figure; checked with check_palette.py (CVD pairs >= 8, normal >= 15).
COL = dict(zero="#E69F00", common="#0072B2", common_zero="#009E73", shared="#D55E00", indep="#555555")
LAB = dict(zero="Rest-time current zeroing", common="Common current states",
           common_zero="Zeroing + common current states", shared="Shared SOC-error structure",
           indep="Independent estimation")
TYPES = [("none", "zero"), ("none", "idle"), ("top", "zero"), ("top", "idle"), ("bottom", "zero"), ("bottom", "idle")]
TYPELAB = {("none", "zero"): "No end visits\nzero parking", ("none", "idle"): "No end visits\nidle parking",
           ("top", "zero"): "Daily full charge\nzero parking", ("top", "idle"): "Daily full charge\nidle parking",
           ("bottom", "zero"): "Daily cut-off\nzero parking", ("bottom", "idle"): "Daily cut-off\nidle parking"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
# Figures are drawn at their final printed size: the text width of the elsarticle preprint is 390 pt = 5.4 in,
# so the font sizes below are the sizes on the page (no scaling by \includegraphics[width=\textwidth]).
W = 5.4


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4, "lines.markersize": 4,
        "pdf.fonttype": 42, "savefig.dpi": 300})


def load(path):
    return [r for r in (json.loads(l) for l in open(path)) if "error" not in r]


def pack_values(rows, metric, key):
    """key(r) -> tuple identifying (condition, method); returns {key: {pack k: array(5 levels)}}."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(metric) is None:
            continue
        acc[key(r)][r["k"]].append(np.asarray(r[metric], float).reshape(5, 2).mean(1))
    return {kk: {k: np.mean(v, 0) for k, v in d.items()} for kk, d in acc.items()}


def cond_ratio(pv, knum, kden):
    a, b = pv.get(knum), pv.get(kden)
    if not a or not b:
        return None
    ks = sorted(set(a) & set(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.array([np.where(b[k] == 0, np.where(a[k] == 0, 1.0, np.inf), a[k] / b[k]) for k in ks])
    return np.median(R, 0)


def bottom_legend(fig, handles, ncol, **kw):
    """All legends sit below the panels, centred at the bottom edge of the figure (house rule)."""
    kw.setdefault("columnspacing", 1.2)
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, frameon=False, **kw)


def panel(ax, letter):
    """Panel label only, no subtitle (house rule); what the panel shows goes into the caption."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold")


def type_ticks(ax, show=True):
    """Two-level pack-type axis: parking current (zero, idle) at each tick, end visits centred under each pair."""
    ax.set_xticks(range(6))
    ax.set_xticklabels(["zero", "idle"] * 3, fontsize=6.5)
    if not show:
        ax.tick_params(labelbottom=False)
        return
    for g, lab in enumerate(("None", "Top", "Bottom")):
        ax.annotate(lab, xy=(2 * g + 0.5, 0), xycoords=("data", "axes fraction"), xytext=(0, -13),
                    textcoords="offset points", ha="center", va="top", annotation_clip=False)


def refs(ax):
    ax.axhline(1.0, color=MUTED, lw=0.7, zorder=0)
    ax.axhline(0.8, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=-1)
