"""Figure for a model that reads Urdu: answers changed by each cache setting, and the odds at equal margin.

python kv/plot_kv_margin.py results/kv/<model>_calibrated_summary.json assets/kv_cache_<model>.png "title"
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
CFGS = [("tok8", "8-bit\nper token"), ("kivi4", "4-bit\nKIVI-style"), ("kivi2", "2-bit\nKIVI-style"),
        ("tok4", "4-bit\nper token"), ("tok3", "3-bit\nper token"), ("tok2", "2-bit\nper token")]
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
x = np.arange(len(CFGS))
w = 0.26

ax = axes[0]
for k, (lg, name, color) in enumerate(LANGS):
    vals = [100 * L[lg]["configs"][c]["flips_raw"] for c, _ in CFGS]
    ax.bar(x + (k - 1) * w, vals, w - 0.03, color=color, label=name, zorder=3)
ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=9)
ax.set_ylim(0, 92)
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.set_ylabel("Answers changed by the cache setting (%)")
ax.set_title("1. Answers changed by the cache", loc="left", fontsize=11.5, pad=10)
acc = {lg: 100 * L[lg]["acc_raw"] for lg, _, _ in LANGS}
most = max(abs(100 * L[lg]["configs"][c]["acc_raw"] - acc[lg]) for lg, _, _ in LANGS for c, _ in CFGS[:3])
ax.text(0.02, 0.97, f"Unquantized accuracy: English {acc['eng_Latn']:.1f}%, Urdu script {acc['urd_Arab']:.1f}%, "
        f"Roman Urdu {acc['urd_Latn']:.1f}%.\nThe three settings on the left move accuracy by {most:.1f} points at most.",
        transform=ax.transAxes, va="top", fontsize=9, color=MUTED)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=9.5)

ax = axes[1]
ax.axhline(1, color=MUTED, lw=1, zorder=1)
for k, (lg, name, color) in enumerate(LANGS[1:]):
    pos = x + (k - 0.5) * 0.22
    def val(c, key, i=None):
        v = L[lg]["configs"][c][key] if i is None else L[lg]["configs"][c][key][i]
        return np.nan if v is None else v
    orr = np.array([val(c, "mh_or_margin_matched") for c, _ in CFGS], dtype=float)
    lo = np.array([val(c, "mh_or_ci", 0) for c, _ in CFGS], dtype=float)
    hi = np.array([val(c, "mh_or_ci", 1) for c, _ in CFGS], dtype=float)
    lo = np.where(np.isnan(lo), orr, lo)
    hi = np.where(np.isnan(hi), orr, hi)
    for j, (c, _) in enumerate(CFGS):   # no English answer changed: the odds ratio is not defined
        if np.isnan(orr[j]) and k == 0:
            ax.text(x[j], 1.0, "no English\nchange", ha="center", va="center", fontsize=8, color=MUTED, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.errorbar(pos, orr, yerr=[orr - lo, hi - orr], fmt="o", ms=7, color=color, ecolor=color,
                elinewidth=2, capsize=0, label=f"{name} vs English", zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
ax.set_yscale("log")
ax.set_ylim(0.05, 14)
ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4], ["0.125", "0.25", "0.5", "1", "2", "4"])
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=9)
ax.set_ylabel("Odds of a changed answer, Urdu vs English")
ax.set_title("2. At the same margin", loc="left", fontsize=11.5, pad=10)
ax.text(0.02, 0.97, "Questions compared within five bins of margin (lead of the chosen\nletter); "
        "1 = same odds. Lines: 95% bootstrap intervals.", transform=ax.transAxes, va="top", fontsize=9, color=MUTED)
ax.legend(frameon=False, loc="lower right", fontsize=9.5)
if title:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.01, "Belebele, the same questions in each language; prompt cached at the setting shown, "
         "answer read from the next token. CPU, December 2026.", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95 if title else 1))
fig.savefig(out, dpi=150)
print("saved", out)
