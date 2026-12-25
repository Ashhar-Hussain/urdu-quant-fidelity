# Is low-bit quantization lossless in Urdu? English, Urdu script and Roman Urdu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/urdu-quant-fidelity/blob/main/notebooks/urdu_quant_fidelity.ipynb)

Quantized language models are usually checked on English benchmarks. This study asks whether a quantized model that looks lossless in English stays lossless in Urdu, written in its own script and in Roman letters. Urdu text costs 2.2 (Roman Urdu) to 3.2 (Urdu script) times as many tokens as English for the same passages, so every quantization error has more chances to accumulate.

Each quantized model is compared with its 16-bit original on the same, parallel inputs:

- **Task accuracy and answer flips** on [Belebele](https://huggingface.co/datasets/facebook/belebele): the same 900 reading-comprehension questions in English (`eng_Latn`), Urdu script (`urd_Arab`) and Roman Urdu (`urd_Latn`), and on my [150 Urdu pragmatics items](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot).
- **Distribution fidelity** on the 488 Belebele passages: the expected acceptance rate (the share of next-token probability on which the two models agree, that is, 1 minus the total variation distance), top-1 agreement, KL divergence and perplexity.

Models: Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct (the notebook uses Qwen2.5-7B-Instruct instead on GPUs with more than 39 GB). Formats: bitsandbytes 8-bit (LLM.int8), NF4 and FP4. HQQ at 4, 3 and 2 bits is in the notebook but did not run (see Limitations).

## Results

Run on one NVIDIA L4 GPU (24 GB) on 4 December 2026. All numbers: [results/quant_results.json](results/quant_results.json).

![Share of answers changed by quantization](assets/flip_rates.png)

**1. At 8 bits, accuracy hides the change.** On Qwen2.5-3B, LLM.int8 keeps Belebele accuracy within one point in every language (English 86.0% to 85.9%, Urdu script 51.3% to 51.4%, Roman Urdu 38.6% to 39.6%; every 95% interval includes zero). Yet it changes 5.0% of the English answers, 19.6% of the Urdu-script answers (3.9 times as many) and 26.6% of the Roman Urdu answers (5.3 times). On Qwen2.5-1.5B the ratios are 3.6 and 3.8, and Urdu-script accuracy does drop, by 2.3 points (95% interval -4.2 to -0.6).

**2. The token distributions agree less in Urdu.** On the same 488 passages, the 8-bit 3B model picks the same next token as its 16-bit original 93.0% of the time in English, 86.1% in Urdu script and 75.9% in Roman Urdu (expected acceptance rate 0.941, 0.893 and 0.843).

**3. At 4 bits, Urdu script loses about twice as much accuracy as English.** On the 3B model, NF4 costs 3.1 points in English and 6.2 in Urdu script; FP4 costs 7.1 and 15.0. FP4 also cuts the Urdu pragmatics score from 63.3% to 46.0% (McNemar p = 0.0003).

Accuracy change in points, with the share of answers that changed in brackets:

| Model | Format | Memory | English | Urdu script | Roman Urdu | Urdu pragmatics |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 16-bit original | 3.09 GB | 80.1% | 47.0% | 33.4% | 53.3% |
| Qwen2.5-1.5B | INT8 (8-bit) | 1.78 GB | -0.3 (3.4%) | -2.3 (12.3%) | +1.6 (13.1%) | +0.0 (6.7%) |
| Qwen2.5-1.5B | NF4 (4-bit) | 1.12 GB | -6.6 (16.0%) | -8.9 (38.9%) | -2.3 (32.1%) | +2.0 (26.0%) |
| Qwen2.5-1.5B | FP4 (4-bit) | 1.12 GB | -11.2 (25.0%) | -14.2 (50.7%) | -2.7 (48.4%) | -4.0 (32.0%) |
| Qwen2.5-3B | 16-bit original | 6.17 GB | 86.0% | 51.3% | 38.6% | 63.3% |
| Qwen2.5-3B | INT8 (8-bit) | 3.40 GB | -0.1 (5.0%) | +0.1 (19.6%) | +1.0 (26.6%) | -0.7 (14.7%) |
| Qwen2.5-3B | NF4 (4-bit) | 2.01 GB | -3.1 (7.0%) | -6.2 (32.2%) | -3.8 (38.6%) | -2.7 (18.7%) |
| Qwen2.5-3B | FP4 (4-bit) | 2.01 GB | -7.1 (15.8%) | -15.0 (51.2%) | -10.3 (61.2%) | -17.3 (41.3%) |

## Part 2: the key-value cache, where Urdu pays twice

A language model keeps a key-value (KV) cache of everything it has read, and serving systems now store that cache in 8, 4 or even 2 bits to save memory. Urdu pays twice here: it needs more tokens for the same text, so its cache is larger, and each cached token may tolerate less rounding. Part 2 measures both on CPU with small open models; the scripts are in [`kv/`](kv).

### How many more tokens does Urdu cost?

![Tokens for the same passages relative to English, by tokenizer](assets/tokenizer_tax.png)

Over Belebele's 488 parallel passages, Urdu script costs 1.4 (BLOOM) to 3.2 (Qwen2.5 and Qwen3) times as many tokens as English, and Roman Urdu about twice as many with every tokenizer (1.9 to 2.2). Newer tokenizers cut the cost of Urdu script (Qwen3.5: 2.0 times, against 3.2 for Qwen2.5) but not of Roman Urdu, which now costs more than Urdu script in five of the eight distinct tokenizers. Tokens are what a user waits for, pays for and stores: for Qwen2.5-0.5B, a Belebele question with its passage needs about 1.9 MB of 16-bit KV cache in English, 5.5 MB in Urdu script and 3.8 MB in Roman Urdu. Numbers: [`results/kv/tokenizer_tax.json`](results/kv/tokenizer_tax.json) (`python kv/tokenizer_tax.py`). Llama 3, Gemma 3 and Mistral Nemo tokenizers were read from public copies of the models (unsloth), which carry the same tokenizer files.

### Does a low-precision KV cache change Urdu answers more?

Method: the prompt runs once except its last token; its cache is then stored at the setting under test, and the last token reads the answer letter from that stored cache, as every token generated after a cached prompt does. Six settings: 8, 4, 3 and 2 bits with one scale per token, and 4 and 2 bits KIVI-style (keys scaled per channel over blocks of 32 tokens, values per token in groups of 32 channels, the latest 32 tokens kept in full precision). Each setting is compared with the unquantized cache on the same question.

Three models, on CPU, each on the same 300 Belebele questions in every language: Qwen2.5-1.5B and Qwen3-1.7B-Base in 16 bits (bfloat16, as servers run them), which read Urdu, and Qwen2.5-0.5B in 32 bits, which does not. For the 1.5B model, the cache for one question takes 4.5 MB in English, 13.0 MB in Urdu script and 9.2 MB in Roman Urdu; for Qwen3-1.7B, which keeps four times as many key-value heads, 18.1, 51.9 and 36.6 MB.

#### A model that reads Urdu: Qwen2.5-1.5B

![Answers changed by each cache setting, and odds at equal margin, for Qwen2.5-1.5B](assets/kv_cache_qwen2.5-1.5b.png)

It scores 69.3% in English, 40.7% in Urdu script and 31.0% in Roman Urdu, and it uses the passages: without them its accuracy falls to 42.0%, 21.3% and 26.7%.

**1. An 8-bit cache, or a 4-bit KIVI-style one, is close to free in all three.** The 8-bit cache changes 4.3% of the English answers, 4.7% of the Urdu-script ones and 5.7% of the Roman Urdu ones; 4-bit KIVI-style changes 0.7%, 4.0% and 3.0%. Neither moves accuracy by more than 1.3 points.

**2. At 2 bits, Urdu answers change three times as often, and accuracy does not show it.** A 2-bit KIVI-style cache changes 6.0% of the English answers but 19.0% of the Urdu-script answers and 17.3% of the Roman Urdu ones, while accuracy moves by less than one point in every language (English 69.3% to 68.7%, Urdu script 40.7% to 40.0%, Roman Urdu 31.0% to 31.7%). As with the weights in Part 1, accuracy hides the change.

**3. Most of that gap is the model being less sure in Urdu.** Its chosen letter leads the next by a median of 0.53 in English, against 0.14 in Urdu script and 0.12 in Roman Urdu. Compared at equal margin, the 2-bit KIVI-style odds ratio is 1.61 (0.77 to 3.85) for Urdu script and 1.01 (0.51 to 2.39) for Roman Urdu.

**4. One scale per token breaks the cache at 4 bits and below, in every language** (English accuracy falls from 69.3% to 32.0% at 4 bits). A few key channels are far larger than the rest: in all three languages a token's keys span about 16 times their typical size, and for 77% to 80% of tokens the largest sits in the same channel, so one 4-bit step is about as large as a typical key (`kv/key_outliers.py`). There the odds ratios at equal margin lean above 1 for both forms of Urdu (1.26 to 1.90), and clearly so for Roman Urdu at 4 bits (1.66, 1.09 to 2.43) and 2 bits (1.90, 1.27 to 2.86).

Answers changed (accuracy change in points), and the odds of a changed answer in Urdu against English at equal margin (95% bootstrap interval over questions):

| Cache setting | English | Urdu script | Roman Urdu | Odds ratio, Urdu script | Odds ratio, Roman Urdu |
| --- | --- | --- | --- | --- | --- |
| 8-bit per token | 4.3% (-1.0) | 4.7% (-1.3) | 5.7% (+0.3) | 0.27 (0.07 to 0.87) | 0.58 (0.24 to 1.66) |
| 4-bit KIVI-style | 0.7% (-0.7) | 4.0% (+0.0) | 3.0% (+0.7) | 0.72 (0.24 to 2.42) | 0.43 (0.13 to 1.65) |
| 2-bit KIVI-style | 6.0% (-0.7) | 19.0% (-0.7) | 17.3% (+0.7) | 1.61 (0.77 to 3.85) | 1.01 (0.51 to 2.39) |
| 4-bit per token | 59.3% (-37.3) | 61.7% (-12.0) | 66.7% (-9.0) | 1.37 (0.91 to 2.00) | 1.66 (1.09 to 2.43) |
| 3-bit per token | 50.7% (-27.0) | 56.0% (-11.0) | 60.0% (-9.3) | 1.35 (0.93 to 1.94) | 1.26 (0.83 to 1.89) |
| 2-bit per token | 70.0% (-43.3) | 65.7% (-15.3) | 76.3% (-8.3) | 1.32 (0.89 to 1.96) | 1.90 (1.27 to 2.86) |

#### A second model that reads Urdu: Qwen3-1.7B-Base

![Answers changed by each cache setting, and odds at equal margin, for Qwen3-1.7B-Base](assets/kv_cache_qwen3-1.7b-base.png)

It scores 75.3% in English, 52.0% in Urdu script and 33.7% in Roman Urdu; without the passages, 48.3%, 29.7% and 27.7%.

**5. The safe settings stay safe.** The 8-bit cache changes 0.3%, 2.3% and 1.3% of the answers, and 4-bit KIVI-style 1.0%, 2.7% and 2.7%, with accuracy within one point.

**6. At 2 bits, five times as many Urdu answers change, again without showing in accuracy:** 2.7% in English against 14.7% in Urdu script and 13.0% in Roman Urdu, with accuracy within 2.3 points (English +0.7, Urdu script -2.3, Roman Urdu +1.3). At equal margin the odds ratios are 1.94 (0.93 to 4.87) and 1.49 (0.68 to 4.45): higher than in the 1.5B model, but the intervals still include 1.

**7. Here one scale per token at 4 bits hits Urdu script much harder.** It costs English 7.7 points (75.3% to 67.7%) but Urdu script 23.3 points (52.0% to 28.7%), and at equal margin the odds that an Urdu-script answer changes are about twice those for English (odds ratio 1.99, 1.34 to 3.03). This is not a difference in outlier keys: the range of a token's keys is about 37 times its typical size in all three languages. Nor is it length alone, since Roman Urdu prompts are twice as long as English ones and Roman Urdu answers are less likely to change at equal margin (0.50, 0.31 to 0.78). Why Urdu script is hit harder is still open.

| Cache setting | English | Urdu script | Roman Urdu | Odds ratio, Urdu script | Odds ratio, Roman Urdu |
| --- | --- | --- | --- | --- | --- |
| 8-bit per token | 0.3% (+0.3) | 2.3% (+0.0) | 1.3% (-0.3) | 0.35 (0.10 to 1.27) | 0.29 (0.09 to 1.09) |
| 4-bit KIVI-style | 1.0% (-0.3) | 2.7% (+0.7) | 2.7% (-0.7) | not defined* | not defined* |
| 2-bit KIVI-style | 2.7% (+0.7) | 14.7% (-2.3) | 13.0% (+1.3) | 1.94 (0.93 to 4.87) | 1.49 (0.68 to 4.45) |
| 4-bit per token | 24.3% (-7.7) | 56.0% (-23.3) | 35.3% (-0.7) | 1.99 (1.34 to 3.03) | 0.50 (0.31 to 0.78) |
| 3-bit per token | 59.0% (-37.3) | 71.7% (-26.7) | 76.0% (-8.0) | 1.17 (0.83 to 1.68) | 1.12 (0.75 to 1.72) |
| 2-bit per token | 71.3% (-46.7) | 73.3% (-25.7) | 72.7% (-11.0) | 1.15 (0.82 to 1.65) | 1.16 (0.75 to 1.82) |

\* No English answer changed once the letter habit is removed, so there is nothing to compare against.

#### A model that does not read Urdu: Qwen2.5-0.5B

![Changed answers before and after removing the letter habit, and odds at equal margin](assets/kv_cache_qwen2.5-0.5b.png)

**8. At first sight, the cache spares Urdu.** A 4-bit cache with one scale per token changes 41.3% of the English answers (accuracy 46.3% to 37.0%, McNemar p = 0.002) but only 12.3% of the Urdu-script answers and 29.0% of the Roman Urdu ones.

**9. That is because this model does not read Urdu.** It answers "A" to 96% of the Urdu-script questions and 88% of the Roman Urdu ones (33% in English), and it scores 20.0% and 22.3%, at or below the 25% chance level. Taking the passage out of the prompt cuts its English accuracy from 46.3% to 30.0% but leaves Urdu where it was (20.0% to 19.7% in Urdu script, 22.3% to 22.0% in Roman Urdu). An answer that is "A" whatever the question says leaves a noisy cache little to change.

**10. Without that habit, Urdu answers change more often.** Dividing each letter's probability by its average for that language and setting (leaving the question itself out of the average) spreads the answers over all four letters. Then an 8-bit cache changes 2.7% of the English answers, 9.3% of the Urdu-script answers and 12.3% of the Roman Urdu ones, and a 2-bit KIVI-style cache 21.3%, 39.7% and 34.7%.

**11. At the same margin, the gap goes away.** Without the habit, the model is barely decided in Urdu: its chosen letter leads the next one by a median of 0.04 in Urdu script and 0.035 in Roman Urdu, against 0.16 in English. Comparing questions within five bins of this margin, no setting gives Urdu answers higher odds of changing than English ones (odds ratios 0.54 to 1.16, and no interval lies wholly above 1), although at 8 bits and 4-bit KIVI-style, where few answers change, the intervals are wide. For this model, Urdu answers are more fragile only because the model is less sure of them. This is the confidence check that Part 1 left open, done here for the cache.

**12. Here too, per-channel keys make 4 bits almost free.** The 4-bit KIVI-style cache changes 1.7% to 7.3% of the answers (after removing the habit) and moves accuracy by less than half a point in every language, while the 4-bit cache with one scale per token changes 40.0% to 54.7%.

Answers changed as the model gives them / after removing the letter habit, and the odds of a changed answer in Urdu against English at equal margin (95% bootstrap interval over questions):

| Cache setting | English | Urdu script | Roman Urdu | Odds ratio, Urdu script | Odds ratio, Roman Urdu |
| --- | --- | --- | --- | --- | --- |
| 8-bit per token | 3.3% / 2.7% | 1.3% / 9.3% | 2.0% / 12.3% | 0.92 (0.41 to 2.74) | 1.04 (0.41 to 3.00) |
| 4-bit KIVI-style | 3.0% / 1.7% | 1.0% / 7.3% | 3.7% / 6.0% | 1.16 (0.45 to 5.54) | 0.73 (0.24 to 3.61) |
| 2-bit KIVI-style | 22.7% / 21.3% | 6.7% / 39.7% | 13.3% / 34.7% | 0.96 (0.62 to 1.54) | 0.54 (0.32 to 0.87) |
| 4-bit per token | 41.3% / 40.0% | 12.3% / 43.7% | 29.0% / 54.7% | 0.61 (0.40 to 0.93) | 1.08 (0.72 to 1.65) |
| 3-bit per token | 58.3% / 60.3% | 24.3% / 63.7% | 38.7% / 62.7% | 0.84 (0.56 to 1.29) | 0.80 (0.53 to 1.18) |
| 2-bit per token | 72.7% / 75.3% | 21.0% / 70.0% | 44.0% / 75.7% | 0.83 (0.52 to 1.32) | 0.89 (0.57 to 1.37) |

**What this means.** For Urdu, an 8-bit cache or a 4-bit KIVI-style cache kept the answers in both models that read Urdu. A 2-bit cache changed three to five times as many Urdu answers as English ones without showing in accuracy, so accuracy alone cannot certify it. One scale per token at 4 bits or below should not be used, and on Qwen3-1.7B it cost Urdu script three times the accuracy it cost English. And a low-bit cache can look harmless in a language only because the model is not reading that language: before calling a setting safe for Urdu, check that the model answers Urdu questions above chance, and compare answers at equal confidence. Numbers: [`results/kv/`](results/kv) (`kv/analyze.py`, `kv/analyze_passage.py`, `kv/analyze_calibrated.py`; figures: `kv/plot_kv_margin.py`, `kv/plot_kv_habit.py`).

### Dropping cached tokens instead of rounding them

The other way to shrink a cache is to keep fewer tokens. StreamingLLM (Xiao et al., ICLR 2024) keeps the first few tokens and the most recent ones; SnapKV (Li et al., NeurIPS 2024) keeps the tokens that the end of the prompt attends to most. This is where Urdu's extra tokens could matter most, because a budget counted in tokens holds less of an Urdu passage.

Method: the same 300 questions and the same read-out as above, with the reduced cache read by the last token at its true position. The tokens to keep are chosen once the whole prompt has been read, as SnapKV does, so the keys and values of the kept tokens were computed with the whole passage in view. Two ways to choose:

- **first + recent** (StreamingLLM-style): the first 4 tokens and the most recent ones;
- **by attention** (SnapKV-style): the last 16 tokens, plus the tokens those 16 attended to most (summed over them and over the query heads that share a key-value head, then max-pooled over 7 neighbouring positions), chosen separately in every layer and key-value head.

Two budgets: a quarter of the prompt's tokens, the same share in every language (as H2O, Zhang et al., NeurIPS 2023, counts its budget), or 128 tokens, the same memory in every language (as StreamingLLM and SnapKV count theirs). Both are compared with 4-bit and 2-bit KIVI-style rounding, whose memory counts the 16-bit scale and minimum stored for every group of 32 values (one extra bit per value) and the latest 32 tokens kept in 16 bits. Choosing by attention needs the attention weights, which PyTorch's plain ("eager") attention code returns, so this is a separate run. The settings it shares with the first run changed about as many answers again: 2-bit KIVI-style changed 6.0%, 19.3% and 21.0% (first run: 6.0%, 19.0% and 17.3%) on Qwen2.5-1.5B, and 2.7%, 14.0% and 12.3% (2.7%, 14.7% and 13.0%) on Qwen3-1.7B.

**How much of a change is arithmetic alone?** Each run is exactly reproducible: rerunning 100 questions per language with either attention code gives the same answers to the last digit. But the two codes, both in 16-bit arithmetic, give a different unquantized answer for 10.3% of the English questions, 21.0% of the Urdu-script ones and 33.3% of the Roman Urdu ones (all 300 questions, Qwen2.5-1.5B). The answers that move are close calls (median margin 0.06 to 0.12, against 0.13 to 0.43 for all questions), and they move two to three times as often in Urdu as in English, just as under compression. So a change of arithmetic that nobody would call compression moves about as many Urdu-script answers as a 2-bit cache, and more Roman Urdu ones. Every setting in this study is compared with an unquantized cache computed by the same code, so these differences are not in the counts; but they show why the comparison at equal margin matters, and that a count of changed answers in 16-bit arithmetic needs this baseline beside it. (`kv/numerics_check.py`, `kv/analyze_numerics.py`; 32-bit weights for this model need more memory than the 8 GB machine has.)

![Answers changed when cached tokens are dropped or rounded, and odds at equal margin, for Qwen2.5-1.5B](assets/kv_evict_qwen2.5-1.5b.png)

![The same for Qwen3-1.7B-Base](assets/kv_evict_qwen3-1.7b-base.png)

**13. For Urdu script, dropping tokens chosen by attention changed fewer answers than rounding them to 2 bits at the same memory.** Keeping a quarter of the cache by attention changed 6.0% of the Urdu-script answers on Qwen2.5-1.5B and 9.0% on Qwen3-1.7B, against 19.3% and 14.0% for 2-bit KIVI-style rounding, which also takes 25% of the memory (same questions, exact McNemar p < 0.001 and p = 0.04). Keeping 128 tokens by attention, 30% of the memory, changed 6.0% on both models (p < 0.001 against 2-bit rounding on both). For Roman Urdu the two models disagree at a quarter (9.0% against 21.0%, but 13.7% against 12.3%).

**14. English loses most when a quarter is kept.** A quarter of an English cache is 39 tokens on average, against 113 in Urdu script, because the same passage costs three times as many tokens. Keeping a quarter changed 7.3% to 18.7% of the English answers and cost 1.7 to 4.3 points of accuracy (Qwen3-1.7B, first + recent: 75.3% to 72.0%, McNemar p = 0.03), against 2.7% to 6.0% for 2-bit rounding (which takes 36% of the memory in English: its 32 recent tokens in 16 bits are a larger part of a short prompt). With so few tokens, choosing by attention did worse in English than keeping the most recent ones, on both models (18.7% against 8.7%, p < 0.001; 14.7% against 7.3%, p = 0.001).

**15. Equal share or equal memory decides which language looks fragile.** With a quarter of the cache kept, Urdu answers were less likely to change than English ones at the same margin: odds ratios 0.12 to 0.60, and seven of the eight intervals lie below 1. With 128 tokens for every language, which is the same memory, English keeps 82% of its cache and changes 0.7% to 1.3% of its answers, while Urdu script keeps 30% and changes 6.0% to 10.3%, and Roman Urdu keeps 43% and changes 5.7% to 7.3%. At the same margin all eight odds ratios are above 1 (1.95 to 21.3) and five intervals start above 1, but only 1 to 4 of the 300 English answers changed, so no interval has an upper end.

Answers changed (accuracy change in points), the memory of each cache against a 16-bit cache, and the odds of a changed answer in Urdu against English at equal margin (95% bootstrap interval over questions):

| Qwen2.5-1.5B | Memory (English / Urdu script / Roman Urdu) | English | Urdu script | Roman Urdu | Odds ratio, Urdu script | Odds ratio, Roman Urdu |
| --- | --- | --- | --- | --- | --- | --- |
| 4-bit KIVI-style | 46% / 36% / 39% | 0.3% (+0.3) | 3.7% (+1.0) | 3.0% (+0.0) | 0.98 (0.35 to 4.27) | 0.53 (0.17 to 2.63) |
| 2-bit KIVI-style | 36% / 25% / 27% | 6.0% (+1.0) | 19.3% (-1.7) | 21.0% (-1.0) | 1.05 (0.58 to 1.99) | 0.87 (0.49 to 1.70) |
| Keep 25%: first + recent | 25% / 25% / 25% | 8.7% (-1.7) | 10.7% (+1.3) | 14.0% (+0.3) | 0.23 (0.10 to 0.43) | 0.60 (0.35 to 1.07) |
| Keep 25%: by attention | 25% / 25% / 25% | 18.7% (-4.3) | 6.0% (+1.0) | 9.0% (-2.0) | 0.12 (0.05 to 0.26) | 0.44 (0.26 to 0.76) |
| Keep 128 tokens: first + recent | 82% / 30% / 43% | 0.7% (+0.3) | 8.7% (+1.0) | 7.3% (-1.3) | 2.12 (0.70 to no upper end) | 3.13 (1.08 to no upper end) |
| Keep 128 tokens: by attention | 82% / 30% / 43% | 1.0% (+0.7) | 6.0% (+1.0) | 7.0% (-2.0) | 1.95 (0.57 to no upper end) | 2.98 (1.01 to no upper end) |

| Qwen3-1.7B-Base | Memory (English / Urdu script / Roman Urdu) | English | Urdu script | Roman Urdu | Odds ratio, Urdu script | Odds ratio, Roman Urdu |
| --- | --- | --- | --- | --- | --- | --- |
| 4-bit KIVI-style | 46% / 36% / 39% | 1.7% (+0.3) | 2.7% (+0.7) | 2.7% (+0.3) | 6.00 (1.23 to no upper end) | 3.05 (0.60 to no upper end) |
| 2-bit KIVI-style | 36% / 25% / 27% | 2.7% (+0.7) | 14.0% (-1.0) | 12.3% (+3.0) | 1.41 (0.70 to 3.23) | 1.07 (0.50 to 2.65) |
| Keep 25%: first + recent | 25% / 25% / 25% | 7.3% (-3.3) | 10.3% (+1.3) | 10.7% (+1.0) | 0.50 (0.28 to 0.93) | 0.30 (0.15 to 0.61) |
| Keep 25%: by attention | 25% / 25% / 25% | 14.7% (-3.7) | 9.0% (+1.3) | 13.7% (+1.0) | 0.31 (0.16 to 0.54) | 0.31 (0.18 to 0.53) |
| Keep 128 tokens: first + recent | 82% / 30% / 43% | 1.3% (+0.3) | 10.3% (+1.3) | 5.7% (+0.3) | 21.27 (5.35 to no upper end) | 6.51 (1.55 to no upper end) |
| Keep 128 tokens: by attention | 82% / 30% / 43% | 1.0% (+1.0) | 6.0% (+1.3) | 6.3% (+0.0) | 3.08 (1.12 to no upper end) | 2.29 (0.77 to no upper end) |

Unquantized accuracy in this run: Qwen2.5-1.5B 69.3%, 40.7% and 33.0%; Qwen3-1.7B-Base 75.3%, 52.3% and 32.7%. Where only one or a few English answers changed (4-bit KIVI-style and 128 tokens), the odds ratios rest on very few questions and move a lot between runs: the first run had no English change at all for 4-bit KIVI-style on Qwen3-1.7B once the letter habit was removed.

**What this means for dropping tokens.** Whether dropping tokens looks safe for Urdu depends on how the budget is counted. As a share of the prompt, Urdu gets about three times as many tokens as English, and its answers change less. Counted in tokens (and a cached token costs the same memory in every language), the same budget holds a third of an Urdu-script passage, and Urdu answers changed for 6% to 10% of the questions against about 1% in English. A comparison of eviction across languages should say which budget it used, and a budget in tokens should be checked in the language that needs the most tokens. At the same memory, keeping the tokens chosen by attention disturbed Urdu-script answers less than rounding the cache to 2 bits, and 4-bit KIVI-style rounding, at 36% to 39% of the memory, changed the fewest (2.7% to 3.7%). Numbers: [`results/kv/`](results/kv) (`kv/kv_evict.py`, `kv/analyze_evict.py`; figures: `kv/plot_kv_evict.py`).

## Prior work

- **Flips.** Dutta et al. ([Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141), NeurIPS 2024) showed that compressed LLMs can keep benchmark accuracy within about 2 points while changing many more answers, and proposed flips and KL divergence as distance metrics. Both parts here use the same idea, measured separately for each language.
- **Quantization across languages.** Marchisio et al. ([How Does Quantization Affect Multilingual LLMs?](https://aclanthology.org/2024.findings-emnlp.935/), Findings of EMNLP 2024) found that non-Latin-script languages suffer most and that automatic metrics underestimate the harm human raters see. Part 1 points the same way for Urdu script, with smaller open models, and adds Roman Urdu: the same language in Latin letters.
- **KV-cache quantization.** KIVI (Liu et al., ICML 2024) and KVQuant (Hooper et al., NeurIPS 2024) quantize keys per channel because a few key channels hold very large values. The key check in Part 2 finds these outlier channels in all three languages.
- **KV-cache eviction and languages.** Simbalista ([A Multilingual Audit of Numeric Retrieval Failures Under KV-Cache Eviction](https://neurips.cc/virtual/2026/173796), NeurIPS 2026 Workshop on Long-Context Foundation Models) audits KNorm, SnapKV and StreamingLLM on two 7-8B models in seven languages. Chen et al. ([The Pitfalls of KV Cache Compression](https://aclanthology.org/2026.acl-long.1926/), ACL 2026) show that eviction can make a model drop some instructions in multi-instruction prompts.
- **Token cost.** Petrov et al. (NeurIPS 2023) and Ahia et al. (EMNLP 2023) showed that tokenizers charge some languages several times more tokens for the same text. The token counts in Part 2 measure this for Urdu script and Roman Urdu, and turn it into cache memory.

What is different here: one set of questions in English, Urdu script and Roman Urdu; answer-level changes for both the weights and the cache; dropping cached tokens compared with rounding them, at an equal share of the prompt and at equal memory; and checks that separate a language effect from lower confidence and from a habit of answering one letter (comparison at equal margin, the same questions without the passage, and calibrated letter probabilities).

## Limitations

- Both models are far less accurate in Urdu, and Roman Urdu on the 1.5B model is close to the 25% chance level. Less confident answers flip more easily, so part of the gap may come from lower confidence rather than from Urdu itself. Part 1 kept only totals per format, so this needs a rerun with answers saved per question; for the KV cache, Part 2 makes the comparison at equal margin.
- The KV-cache results come from three small models of one family (two Qwen generations), one of which barely reads Urdu (its Urdu answers after removing the letter habit are close to guesses, 28.7% correct in both forms). The 1.5B model ran in 16-bit and the 0.5B model in 32-bit arithmetic, and the 1.5B model reads Urdu-script passages far more than Roman Urdu ones (accuracy without the passage falls by about 19 and 4 points).
- A count of changed answers has a floor set by the arithmetic: on Qwen2.5-1.5B in 16 bits, switching PyTorch's attention code changed 10.3%, 21.0% and 33.3% of the unquantized answers. Part 1 ran in 16 bits on a GPU, where this floor was not measured.
- Dropping tokens was tested once per question, right after the prompt, with the question at its end, so the attention-based choice knew what would be asked. A cache shortened for one question and reused for a follow-up, or shortened step by step during a long answer, could lose more.
- HQQ did not run: the installed transformers version (v5) reports that HQQ "is not available yet" through its quantization config. The results cover the three bitsandbytes formats only.
- Two small models and one prompt format; the 7B model needs a GPU with more than 39 GB.

## Run it

The [notebook](notebooks/urdu_quant_fidelity.ipynb) in this repository includes the outputs of the run reported above. To rerun it, open it with the Colab badge, choose a GPU runtime (24 GB or more), and run all cells. It downloads Belebele from the Hugging Face Hub and the pragmatics items from GitHub.

Part 2 runs on an ordinary CPU (`pip install torch transformers datasets matplotlib`). Each script saves one line per question, so a stopped run carries on where it left off:

```bash
python kv/kv_urdu.py --model Qwen/Qwen2.5-0.5B --n 300 --out results/kv/qwen2.5-0.5b_kv.jsonl
python kv/passage_check.py --model Qwen/Qwen2.5-0.5B --n 300 --out results/kv/qwen2.5-0.5b_nopassage.jsonl
python kv/analyze_calibrated.py results/kv/qwen2.5-0.5b_kv.jsonl --out results/kv/qwen2.5-0.5b_calibrated_summary.json

# dropping tokens against rounding them (16-bit model; eager attention returns the attention weights)
python kv/kv_evict.py --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --n 300 --out results/kv/qwen2.5-1.5b_evict.jsonl
python kv/analyze_evict.py results/kv/qwen2.5-1.5b_evict.jsonl --out results/kv/qwen2.5-1.5b_evict_summary.json
```

## Related studies

- [urdu-cultural-bias-small-llms](https://github.com/Ashhar-Hussain/urdu-cultural-bias-small-llms) and [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot): how small LLMs handle Urdu culture and meaning
- [ami-edge-shift](https://github.com/Ashhar-Hussain/ami-edge-shift): the same compression question for insect camera traps in new regions
- [intent-routing-llm](https://github.com/Ashhar-Hussain/intent-routing-llm): small models versus LLMs under noisy text

## Data and licences

Belebele: Bandarkar et al., ACL 2024 (CC BY-SA 4.0). Urdu pragmatics items: [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot). Code in this repository: MIT.
