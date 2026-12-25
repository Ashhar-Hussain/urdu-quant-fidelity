"""Figure: changed answers before and after removing the letter habit, and the margin-matched odds ratios.

python kv/plot_kv_habit.py results/kv/<model>_calibrated_summary.json assets/kv_cache_<model>.png "title"
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.05]})
x = np.arange(len(CFGS))
w = 0.26


def bars(ax, key, heading):
    for k, (lg, name, color) in enumerate(LANGS):
        vals = [100 * L[lg]["configs"][c][key] for c, _ in CFGS]
        ax.bar(x + (k - 1) * w, vals, w - 0.03, color=color, label=name, zorder=3)
    ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=9)
    ax.set_ylim(0, 92)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_ylabel("Answers changed by the cache setting (%)")
    ax.set_title(heading, loc="left", fontsize=11.5, pad=10)


bars(axes[0], "flips_raw", "1. As the model answers")
share = {lg: L[lg]["most_common_letter_share"] for lg, _, _ in LANGS}
axes[0].text(0.02, 0.97, f"The model answers \"A\" to {share['urd_Arab']:.0%} of the Urdu-script questions\n"
             f"and {share['urd_Latn']:.0%} of the Roman Urdu ones ({share['eng_Latn']:.0%} in English),\n"
             "so few Urdu answers can change.", transform=axes[0].transAxes, va="top", fontsize=9, color=MUTED)
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=9.5)
bars(axes[1], "flips_calibrated", "2. After removing the habit of answering \"A\"")
axes[1].text(0.02, 0.97, "Each letter's probability divided by its average for that\nlanguage and setting; "
             "now Urdu answers change more often.", transform=axes[1].transAxes, va="top", fontsize=9, color=MUTED)

ax = axes[2]
ax.axhline(1, color=MUTED, lw=1, zorder=1)
for k, (lg, name, color) in enumerate(LANGS[1:]):
    pos = x + (k - 0.5) * 0.22
    orr = np.array([L[lg]["configs"][c]["mh_or_margin_matched"] for c, _ in CFGS])
    lo = np.array([L[lg]["configs"][c]["mh_or_ci"][0] for c, _ in CFGS])
    hi = np.array([L[lg]["configs"][c]["mh_or_ci"][1] for c, _ in CFGS])
    ax.errorbar(pos, orr, yerr=[orr - lo, hi - orr], fmt="o", ms=7, color=color, ecolor=color,
                elinewidth=2, capsize=0, label=f"{name} vs English", zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
ax.set_yscale("log")
ax.set_ylim(0.2, 14)
ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
from matplotlib.ticker import NullFormatter, NullLocator
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.set_xticks(x, [lab for _, lab in CFGS], fontsize=9)
ax.set_ylabel("Odds of a changed answer, Urdu vs English")
ax.set_title("3. At the same margin, no sign that Urdu is more fragile", loc="left", fontsize=11.5, pad=10)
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
