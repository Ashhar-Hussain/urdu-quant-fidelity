"""Draw the share of Belebele answers that change after quantization."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "results" / "quant_results.json").read_text())

LANGS = [("eng_Latn", "English", "#257de0"),
         ("urd_Arab", "Urdu script", "#f47230"),
         ("urd_Latn", "Roman Urdu", "#00b894")]
METHODS = [("bnb_int8", "INT8\n(8-bit)"), ("bnb_nf4", "NF4\n(4-bit)"), ("bnb_fp4", "FP4\n(4-bit)")]
MODELS = [("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
          ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
width, gap = 0.26, 0.02
x = np.arange(len(METHODS))
for ax, (key, name) in zip(axes, MODELS):
    m = res["models"][key]["methods"]
    for i, (lg, label, color) in enumerate(LANGS):
        vals = [m[k]["belebele"][lg]["flip_rate"] * 100 for k, _ in METHODS]
        pos = x + (i - 1) * (width + gap)
        bars = ax.bar(pos, vals, width, color=color, label=label, zorder=3,
                      edgecolor="white", linewidth=2)
        # label only the 8-bit group, where accuracy does not move
        b = bars[0]
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{vals[0]:.1f}",
                ha="center", va="bottom", fontsize=9, color="#333333")
    ax.set_xticks(x, [lab for _, lab in METHODS])
    ax.set_title(name, fontsize=11, loc="left", color="#222222")
    ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
    ax.set_ylim(0, 70)
    ax.tick_params(length=0)
axes[0].set_ylabel("Answers changed by quantization (%)")
axes[1].legend(frameon=False, loc="upper left")
fig.suptitle("At 8 bits accuracy moves at most 2.3 points, yet 3.6 to 5.3 times more answers change in Urdu",
             x=0.01, ha="left", fontsize=12.5, color="#111111")
fig.text(0.01, 0.005, "Belebele: the same 900 reading-comprehension questions in each language; "
         "each quantized model compared with its 16-bit original. NVIDIA L4, December 2026.",
         fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
out = ROOT / "assets" / "flip_rates.png"
fig.savefig(out, dpi=160)
print("saved", out)
