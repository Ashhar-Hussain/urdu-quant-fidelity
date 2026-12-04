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

## Limitations

- Both models are far less accurate in Urdu, and Roman Urdu on the 1.5B model is close to the 25% chance level. Less confident answers flip more easily, so part of the gap may come from lower confidence rather than from Urdu itself; a comparison on confidence-matched questions is the next step.
- HQQ did not run: the installed transformers version (v5) reports that HQQ "is not available yet" through its quantization config. The results cover the three bitsandbytes formats only.
- Two small models and one prompt format; the 7B model needs a GPU with more than 39 GB.

## Run it

The [notebook](notebooks/urdu_quant_fidelity.ipynb) in this repository includes the outputs of the run reported above. To rerun it, open it with the Colab badge, choose a GPU runtime (24 GB or more), and run all cells. It downloads Belebele from the Hugging Face Hub and the pragmatics items from GitHub.

## Related studies

- [urdu-cultural-bias-small-llms](https://github.com/Ashhar-Hussain/urdu-cultural-bias-small-llms) and [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot): how small LLMs handle Urdu culture and meaning
- [ami-edge-shift](https://github.com/Ashhar-Hussain/ami-edge-shift): the same compression question for insect camera traps in new regions
- [intent-routing-llm](https://github.com/Ashhar-Hussain/intent-routing-llm): small models versus LLMs under noisy text

## Data and licences

Belebele: Bandarkar et al., ACL 2024 (CC BY-SA 4.0). Urdu pragmatics items: [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot). Code in this repository: MIT.
