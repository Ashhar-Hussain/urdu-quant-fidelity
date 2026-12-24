"""Figure: tokens per Belebele passage relative to English, for each tokenizer (Urdu script and Roman Urdu)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

src = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/kv/tokenizer_tax.json')
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'assets/tokenizer_tax.png')
d = json.loads(src.read_text())
# tokenizers that give identical counts are the same tokenizer: show them once
merged = {}
for k, v in d['tokenizers'].items():
    if 'error' in v:
        continue
    key = (round(v['mean_tokens_eng_Latn'], 3), round(v['mean_tokens_urd_Arab'], 3), round(v['mean_tokens_urd_Latn'], 3))
    if key in merged:
        merged[key] = (merged[key][0] + ' / ' + k, v)
    else:
        merged[key] = (k, v)
items = sorted(merged.values(), key=lambda kv: kv[1]['ratio_urd_Arab_to_eng'])
names = [k for k, _ in items]
ua = [v['ratio_urd_Arab_to_eng'] for _, v in items]
ul = [v['ratio_urd_Latn_to_eng'] for _, v in items]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8.8, 4.6))
y = np.arange(len(names))
for yy, a, b in zip(y, ua, ul):
    ax.plot([min(a, b), max(a, b)], [yy, yy], color="#cccccc", linewidth=2, zorder=1)
ax.scatter(ua, y, s=60, color="#f47230", label="Urdu script", zorder=3)
ax.scatter(ul, y, s=60, color="#00b894", label="Roman Urdu", zorder=3)
for yy, a, b in zip(y, ua, ul):
    ax.text(max(a, b) + 0.06, yy, f"{a:.2f}x", va="center", fontsize=8.5, color="#c4561d")
ax.axvline(1.0, color="#257de0", linewidth=1.2, linestyle="--", zorder=0)
ax.text(1.02, -0.6, "English = 1", color="#257de0", fontsize=8.5, va="center")
ax.set_yticks(y, names)
ax.set_xlabel("Tokens for all passages, relative to the same passages in English")
ax.set_xlim(0.9, max(ua) + 0.5)
ax.set_ylim(-0.9, len(names) - 0.4)
ax.xaxis.grid(True, color="#e6e6e6", zorder=0)
ax.tick_params(length=0)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Urdu script costs 1.4 to 3.2 times as many tokens as the same English text;\nRoman Urdu costs about twice as many with every tokenizer",
             loc="left", fontsize=11.5, color="#111111")
fig.text(0.01, 0.01, f"Belebele: {d['n_passages']} parallel passages. Mirror = the same tokenizer from a public copy of the model.",
         fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out, dpi=160)
print('saved', out)
