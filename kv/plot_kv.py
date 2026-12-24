"""Figure for the KV-cache study: answers changed by each cache setting, and by the model's confidence.

python plot_kv.py results/<model>_kv_summary.json results/<model>_kv.jsonl  ->  kv_flips.png
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

summary = json.loads(Path(sys.argv[1]).read_text())
recs = [json.loads(l) for l in open(sys.argv[2])]
out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('assets/kv_flips.png')
title = sys.argv[4] if len(sys.argv) > 4 else None

LANGS = [("eng_Latn", "English", "#257de0"), ("urd_Arab", "Urdu script", "#f47230"), ("urd_Latn", "Roman Urdu", "#00b894")]
CFGS = [("tok8", "8-bit\nper token"), ("tok4", "4-bit\nper token"), ("tok3", "3-bit\nper token"),
        ("tok2", "2-bit\nper token"), ("kivi4", "4-bit\nKIVI-style"), ("kivi2", "2-bit\nKIVI-style")]
FOCUS = sys.argv[5] if len(sys.argv) > 5 else "tok4"
BINS = [0.0, 0.4, 0.55, 0.7, 0.85, 1.0001]
BIN_LABELS = ["<0.40", "0.40-0.55", "0.55-0.70", "0.70-0.85", "0.85-1.00"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})

ax = axes[0]
width, gap = 0.26, 0.02
x = np.arange(len(CFGS))
for i, (lg, label, color) in enumerate(LANGS):
    L = summary["languages"][lg]["configs"]
    vals = [L[c]["flip_rate"] * 100 for c, _ in CFGS]
    pos = x + (i - 1) * (width + gap)
    ax.bar(pos, vals, width, color=color, label=label, zorder=3, edgecolor="white", linewidth=2)
ax.set_xticks(x, [lab for _, lab in CFGS])
ax.set_ylabel("Answers changed by the cache setting (%)")
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Answers changed, by key-value cache setting", fontsize=11, loc="left", color="#222222")

ax = axes[1]
by = {}
for r in recs:
    by.setdefault(r["lang"], []).append(r)
for lg, label, color in LANGS:
    rs = by[lg]
    conf = np.array([max(r["res"]["fp"]["p4"]) for r in rs])
    flip = np.array([r["res"][FOCUS]["pred"] != r["res"]["fp"]["pred"] for r in rs])
    ys, ns = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (conf >= lo) & (conf < hi)
        ys.append(flip[m].mean() * 100 if m.sum() >= 10 else np.nan)
        ns.append(int(m.sum()))
    ax.plot(range(len(BIN_LABELS)), ys, "o-", color=color, label=label, linewidth=2, markersize=6, zorder=3)
ax.set_xticks(range(len(BIN_LABELS)), BIN_LABELS)
ax.set_xlabel("Model's confidence in its unquantized answer")
ax.set_ylabel(f"Answers changed ({dict(CFGS)[FOCUS].replace(chr(10), ' ')}, %)")
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
ax.tick_params(length=0)
ax.set_title("Same confidence, same language gap?", fontsize=11, loc="left", color="#222222")
ax.text(0.0, -0.22, "Bins with fewer than 10 questions are left out.", transform=ax.transAxes, fontsize=8.5, color="#555555")

if title:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, color="#111111")
fig.text(0.01, 0.005, f"Belebele, the same {summary['n_items']} questions in each language; prompt cached at the setting shown, "
         "answer read from the next token. CPU, December 2026.", fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 0.94 if title else 1))
fig.savefig(out, dpi=160)
print("saved", out)
