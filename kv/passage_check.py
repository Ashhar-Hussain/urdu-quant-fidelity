"""Does the model read the passage at all? The same questions without the passage (Belebele, CPU).

For each item of the KV-cache run, the question and its four options are asked with no passage, in full
precision, and the predicted letter is compared with the prediction made with the passage. Where the
answer does not change, the model was not using the passage, so damage to the passage's cached keys and
values cannot change the answer either. Results go to a JSONL file, one line per item and language.

Run: python kv/passage_check.py --model Qwen/Qwen2.5-0.5B --n 300 --out results/kv/qwen2.5-0.5b_nopassage.jsonl
"""
import argparse, json, os, random, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_urdu import LANGS, load_belebele


def prompt_without_passage(r):
    return (f"Q: {r['question']}\nA: {r['mc_answer1']}\nB: {r['mc_answer2']}\n"
            f"C: {r['mc_answer3']}\nD: {r['mc_answer4']}\nAnswer:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'])
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    data = {lang: load_belebele(lang) for lang in LANGS}
    idx = list(range(len(data['eng_Latn'])))
    random.Random(args.seed).shuffle(idx)
    idx = sorted(idx[:args.n])
    done = set()
    if os.path.exists(args.out):
        done = {(json.loads(l)['lang'], json.loads(l)['i']) for l in open(args.out)}
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).eval()
    head = model.lm_head.weight.float()
    letters = [tok(' ' + c, add_special_tokens=False)['input_ids'][0] for c in 'ABCD']
    t0, count = time.time(), 0
    with open(args.out, 'a') as f, torch.inference_mode():
        for i in idx:
            for lang in LANGS:
                if (lang, i) in done:
                    continue
                ids = tok(prompt_without_passage(data[lang][i]), return_tensors='pt')['input_ids']
                hidden = model.model(ids).last_hidden_state[0, -1]
                logits = F.linear(hidden.float(), head)
                p4 = F.softmax(logits[letters], -1)
                f.write(json.dumps({'lang': lang, 'i': i, 'pred': int(p4.argmax()),
                                    'p4': [round(float(v), 5) for v in p4]}) + '\n')
                f.flush()
                count += 1
                if count % 60 == 0:
                    print(f'{count} done in {(time.time() - t0) / 60:.1f} min', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
