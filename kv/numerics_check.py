"""How much do the unquantized answers depend on the arithmetic? The same questions with 32-bit weights and
SDPA attention (reference), 16-bit (bfloat16) weights with SDPA, and 16-bit weights with eager attention (the
implementation that returns attention weights, used by kv_evict.py). Same prompt and same read-out as kv_urdu.py:
prefill without the last token, then the last token reads the answer letter from the cache.

python kv/numerics_check.py --model Qwen/Qwen2.5-1.5B --n 100 --out results/kv/qwen2.5-1.5b_numerics.jsonl
(32-bit weights of a 1.5B model take about 6 GB of memory; --setups bfloat16:sdpa,bfloat16:eager skips them)
"""
import argparse, gc, json, os, random, sys, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_urdu import LANGS, load_belebele, prompt  # noqa: E402

SETUPS = [('bfloat16', 'sdpa'), ('bfloat16', 'eager'), ('float32', 'sdpa')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', required=True)
    ap.add_argument('--setups', default=','.join(f'{d}:{m}' for d, m in SETUPS),
                    help='comma-separated dtype:attention pairs, run in this order')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = {lang: load_belebele(lang) for lang in LANGS}
    idx = list(range(len(data['eng_Latn'])))
    random.Random(a.seed).shuffle(idx)
    idx = sorted(idx[:300])[:a.n]          # the first n of the 300 questions used in the main runs
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            done.add((r['dtype'], r['attn'], r['lang'], r['i']))
    tok = AutoTokenizer.from_pretrained(a.model)
    letters = [tok(' ' + c, add_special_tokens=False)['input_ids'][0] for c in 'ABCD']
    for dtype, attn in (x.split(':') for x in a.setups.split(',')):
        todo = [(lang, i) for i in idx for lang in LANGS if (dtype, attn, lang, i) not in done]
        if not todo:
            continue
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, dtype),
                                                     attn_implementation=attn).eval()
        head = model.lm_head.weight.float()
        t0 = time.time()
        with open(a.out, 'a') as f, torch.inference_mode():
            for lang, i in todo:
                r = data[lang][i]
                ids = tok(prompt(r), return_tensors='pt')['input_ids']
                cache = model.model(ids[:, :-1], use_cache=True).past_key_values
                hidden = model.model(ids[:, -1:], past_key_values=cache, use_cache=True).last_hidden_state[0, -1]
                logits = F.linear(hidden.float(), head)
                p4 = F.softmax(logits[letters], -1)
                f.write(json.dumps({'dtype': dtype, 'attn': attn, 'lang': lang, 'i': i, 'correct': int(r['correct_answer_num']) - 1,
                                    'pred': int(p4.argmax()), 'p4': [round(float(v), 5) for v in p4]}) + '\n')
                f.flush()
        print(dtype, attn, f'{len(todo)} items in {(time.time() - t0) / 60:.1f} min', flush=True)
        del model, head
        gc.collect()
    print('finished', flush=True)


if __name__ == '__main__':
    main()
