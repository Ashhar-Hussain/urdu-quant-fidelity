"""How uneven are the cached keys and values? Explains why one scale per token fails at 4 bits.

For each question, the prompt is run once and, for every layer, head and token, the range of the
cached key (and value) vector is compared with its typical entry (median absolute value). Also
counted: how often a token's largest key entry sits in the channel that most tokens of that head
share. Medians over layers, then over questions.

python kv/key_outliers.py --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --n 10
"""
import argparse, json, os, random, statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_urdu import LANGS, load_belebele, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'])
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = {lang: load_belebele(lang) for lang in LANGS}
    idx = list(range(len(data['eng_Latn'])))
    random.Random(a.seed).shuffle(idx)
    idx = sorted(idx[:a.n])
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).eval()
    out = {}
    for lang in LANGS:
        rk, rv, same = [], [], []
        for i in idx:
            ids = tok(prompt(data[lang][i]), return_tensors='pt')['input_ids']
            with torch.inference_mode():
                cache = model.model(ids[:, :-1], use_cache=True).past_key_values
            lk, lv, ls = [], [], []
            for layer in cache.layers:
                k = layer.keys.float()[0]
                v = layer.values.float()[0]
                lk.append(((k.amax(-1) - k.amin(-1)) / k.abs().median(-1).values.clamp(min=1e-6)).median().item())
                lv.append(((v.amax(-1) - v.amin(-1)) / v.abs().median(-1).values.clamp(min=1e-6)).median().item())
                ch = k.abs().argmax(-1)
                ls.append(torch.stack([(ch[h] == ch[h].mode().values).float().mean() for h in range(ch.shape[0])]).mean().item())
            rk.append(statistics.median(lk)); rv.append(statistics.median(lv)); same.append(statistics.median(ls))
        out[lang] = {'key_range_over_typical': statistics.median(rk), 'value_range_over_typical': statistics.median(rv),
                     'largest_key_in_shared_channel': statistics.median(same)}
        print(f"{lang}: key range / typical key {out[lang]['key_range_over_typical']:.1f}, "
              f"value range / typical value {out[lang]['value_range_over_typical']:.1f}, "
              f"largest key in the shared channel for {out[lang]['largest_key_in_shared_channel']:.0%} of tokens", flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
