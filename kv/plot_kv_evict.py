"""Figure: dropping cached tokens against rounding them, for one model that reads Urdu.

python kv/plot_kv_evict.py results/kv/<model>_evict_summary.json assets/kv_evict_<model>.png "title"
Left: answers changed by each setting, per language, with the share of the cache each setting keeps.
Right: odds of a changed answer, Urdu against English, compared at equal margin.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

s = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
title = sys.argv[3] if len(sys.argv) > 3 else None
L = s["languages"]

LANGS = [("eng_Latn", "English", "#257de0"), ("urd_Arab", "Urdu script", "#f47230"), ("urd_Latn", "Roman Urdu", "#00b894")]
CFGS = [("kivi4", "4-bit\nKIVI-style"), ("kivi2", "2-bit\nKIVI-style"), ("stream_p25", "25% kept:\nfirst+recent"),
        ("snap_p25", "25% kept:\nattention"), ("stream_t128", "128 kept:\nfirst+recent"),
        ("snap_t128", "128 kept:\nattention")]
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.2, 1]})
x = np.arange(len(CFGS))
w = 0.26

ax = axes[0]
top = 0
for k, (lg, name, color) in enumerate(LANGS):
    vals = [100 * L[lg]["configs"][c]["flips"] for c, _ in CFGS]
    top = max(top, max(vals))
    ax.bar(x + (k - 1) * w, vals, w - 0.03, color=color, label=name, zorder=3)
    for j, (c, _) in enumerate(CFGS):
        mem = 100 * L[lg]["configs"][c]["mean_memory_share"]
        ax.text(x[j] + (k - 1) * w, vals[j] + 0.8, f"{mem:.0f}", ha="center", va="bottom", fontsize=7, color=MUTED)
ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=8.6)
ax.set_ylim(0, max(10, top * 1.25))
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.set_ylabel("Answers changed (%)")
ax.set_title("1. Answers changed: rounding the cache against dropping tokens", loc="left", fontsize=11.5, pad=34)
ax.text(0.0, 1.015, "Small grey numbers: memory of the cache against a 16-bit cache (%), counting the scales\n"
        "of the KIVI-style caches and the 32 recent tokens they keep in 16 bits.",
        transform=ax.transAxes, va="bottom", fontsize=8.6, color=MUTED)
ax.legend(frameon=False, loc="upper left", fontsize=9.5)

ax = axes[1]
ax.axhline(1, color=MUTED, lw=1, zorder=1)
series = []
for k, (lg, name, color) in enumerate(LANGS[1:]):
    def val(c, key, i=None):
        v = L[lg]["configs"][c].get(key)
        if v is not None and i is not None:
            v = v[i]
        return np.nan if v is None else v
    orr = np.array([val(c, "mh_or_margin_matched") for c, _ in CFGS], dtype=float)
    lo = np.array([val(c, "mh_or_ci", 0) for c, _ in CFGS], dtype=float)
    hi = np.array([val(c, "mh_or_ci", 1) for c, _ in CFGS], dtype=float)
    series.append((k, lg, name, color, orr, lo, hi))
finite = np.concatenate([np.concatenate([o, l, h]) for *_, o, l, h in series])
finite = finite[np.isfinite(finite)]
top = 2.0 ** np.ceil(np.log2(max(8.0, finite.max() * 1.6)))     # room above the largest odds ratio
for k, lg, name, color, orr, lo, hi in series:
    pos = x + (k - 0.5) * 0.22
    lo = np.where(np.isnan(lo), orr, lo)
    open_top = np.isnan(hi) & ~np.isnan(orr)   # too few English changes for an upper end
    hi = np.where(np.isnan(hi), orr, hi)
    for j in np.where(open_top)[0]:
        ax.vlines(pos[j], orr[j], top / 1.25, color=color, lw=2, linestyles=(0, (2, 2)), zorder=2)
        ax.plot(pos[j], top / 1.25, marker="^", ms=6, color=color, zorder=3)
    for j, (c, _) in enumerate(CFGS):
        if np.isnan(orr[j]) and k == 0:
            ax.text(x[j], 1.0, "no English\nchange", ha="center", va="center", fontsize=8, color=MUTED, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.errorbar(pos, orr, yerr=[orr - lo, hi - orr], fmt="o", ms=7, color=color, ecolor=color, elinewidth=2,
                capsize=0, label=f"{name} vs English", zorder=3, markeredgecolor="white", markeredgewidth=1.5)
ax.set_yscale("log")
ax.set_ylim(0.05, top)
ticks = [2.0 ** e for e in range(-3, int(np.log2(top)))]
ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=8.6)
ax.set_ylabel("Odds of a changed answer, Urdu vs English")
ax.set_title("2. At the same margin", loc="left", fontsize=11.5, pad=34)
ax.text(0.0, 1.015, "Questions compared within five bins of margin; 1 = same odds. Lines: 95% bootstrap\nintervals; "
        "dashed with an arrow: no upper end, as very few English answers changed.",
        transform=ax.transAxes, va="bottom", fontsize=8.6, color=MUTED)
ax.legend(frameon=False, loc="lower right", fontsize=9.5)
if title:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.01, "Belebele, the same questions in each language; the cache of the prompt is changed, the answer is read "
         "from the next token, which keeps its true position. CPU, December 2026.", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95 if title else 1))
fig.savefig(out, dpi=150)
print("saved", out)
