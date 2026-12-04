# Is low-bit quantization lossless in Urdu? English, Urdu script and Roman Urdu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/urdu-quant-fidelity/blob/main/notebooks/urdu_quant_fidelity.ipynb)

Quantized language models are usually checked on English benchmarks. This study asks whether a quantized model that looks lossless in English stays lossless in Urdu, written in its own script and in Roman letters. Urdu text costs two to three times as many tokens as English for the same content, so every quantization error has more chances to accumulate.

Each quantized model is compared with its 16-bit original on the same, parallel inputs:

- **Task accuracy and answer flips** on [Belebele](https://huggingface.co/datasets/facebook/belebele): the same 899 reading-comprehension questions in English (`eng_Latn`), Urdu script (`urd_Arab`) and Roman Urdu (`urd_Latn`), and on my [150 Urdu pragmatics items](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot).
- **Distribution fidelity** on the 488 Belebele passages: the expected acceptance rate (the share of next-token probability on which the two models agree, that is, 1 minus the total variation distance), top-1 agreement, KL divergence and perplexity.

Models: Qwen2.5-1.5B-Instruct, and Qwen2.5-7B-Instruct on GPUs with more than 39 GB (Qwen2.5-3B-Instruct otherwise). Methods: bitsandbytes 8-bit (LLM.int8), NF4 and FP4; HQQ at 4, 3 and 2 bits.

## Results

Running; this section will hold the tables and figures.

## Run it

Open the [notebook](notebooks/urdu_quant_fidelity.ipynb) with the Colab badge, choose a GPU runtime (24 GB or more), and run all cells. It downloads Belebele from the Hugging Face Hub and the pragmatics items from GitHub.

## Data and licences

Belebele: Bandarkar et al., ACL 2024 (CC BY-SA 4.0). Urdu pragmatics items: [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot). Code in this repository: MIT.
