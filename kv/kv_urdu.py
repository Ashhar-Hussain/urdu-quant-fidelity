"""KV-cache quantization in English, Urdu script and Roman Urdu (Belebele, CPU).

The prompt (passage, question, four options, "Answer:") is run once in full precision except its
last token. Its key-value cache is then stored at lower precision, and the last token reads the
answer letter from that stored cache: the situation of every token a model generates after a
cached prompt, and of a follow-up question over a cached document. Each setting is compared with
the unquantized cache on the same item: answer flips, accuracy, KL divergence of the next-token
distribution and top-1 agreement over the whole vocabulary.

Results are appended to a JSONL file one item at a time, so an interrupted run resumes where it
stopped. Run: python kv/kv_urdu.py --model Qwen/Qwen2.5-0.5B --n 300 --out results/kv/qwen2.5-0.5b_kv.jsonl
(add --dtype bfloat16 for 16-bit weights and activations, as serving systems run larger models)
"""
import argparse, copy, ctypes, gc, json, math, os, random, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = ['eng_Latn', 'urd_Arab', 'urd_Latn']

# name: (bits, key grouping, value grouping, residual recent tokens kept at full precision)
#   'token': per token, over the whole head vector (or groups of `group` channels)
#   'channel': per channel, over chunks of `group` tokens (KIVI-style keys)
CONFIGS = {
    'fp':    None,
    'tok8':  dict(bits=8, k='token', v='token', group=None, residual=0),
    'tok4':  dict(bits=4, k='token', v='token', group=None, residual=0),
    'tok3':  dict(bits=3, k='token', v='token', group=None, residual=0),
    'tok2':  dict(bits=2, k='token', v='token', group=None, residual=0),
    'kivi4': dict(bits=4, k='channel', v='token', group=32, residual=32),
    'kivi2': dict(bits=2, k='channel', v='token', group=32, residual=32),
}


def load_belebele(lang, cache_dir='data'):
    """Belebele test split for one language, cached as JSON lines next to the script."""
    path = os.path.join(cache_dir, f'{lang}.jsonl')
    if not os.path.exists(path):
        from datasets import load_dataset
        os.makedirs(cache_dir, exist_ok=True)
        load_dataset('facebook/belebele', lang, split='test').to_json(path, force_ascii=False)
    return [json.loads(l) for l in open(path)]


def prompt(r):
    return (f"P: {r['flores_passage']}\nQ: {r['question']}\nA: {r['mc_answer1']}\nB: {r['mc_answer2']}\n"
            f"C: {r['mc_answer3']}\nD: {r['mc_answer4']}\nAnswer:")


def fake_quant(x, bits, dim):
    """Asymmetric uniform quantization with min and max taken along `dim`; returns dequantized values.

    The rounding is done in 32-bit floats whatever the cache's own type, so a 16-bit cache only adds
    its usual rounding when the result is stored back."""
    dtype = x.dtype
    x = x.float()
    mn = x.amin(dim=dim, keepdim=True)
    mx = x.amax(dim=dim, keepdim=True)
    levels = 2 ** bits - 1
    scale = (mx - mn).clamp(min=1e-8) / levels
    return (torch.round((x - mn) / scale).clamp(0, levels) * scale + mn).to(dtype)


def quant_per_token(x, bits, group):
    # x: [batch, heads, tokens, head_dim]
    b, h, t, d = x.shape
    g = d if group is None else group
    return fake_quant(x.reshape(b, h, t, d // g, g), bits, dim=-1).reshape(b, h, t, d)


def quant_per_channel(x, bits, group):
    # statistics per channel over chunks of `group` tokens
    b, h, t, d = x.shape
    n = (t // group) * group
    if n == 0:
        return x
    head = fake_quant(x[:, :, :n].reshape(b, h, n // group, group, d), bits, dim=3).reshape(b, h, n, d)
    return torch.cat([head, x[:, :, n:]], dim=2)


def quantize_tensor(x, kind, cfg):
    t = x.shape[2]
    r = min(cfg['residual'], t)
    old, recent = x[:, :, :t - r], x[:, :, t - r:]
    if old.shape[2] == 0:
        return x
    if kind == 'token':
        old = quant_per_token(old, cfg['bits'], cfg['group'] if cfg['group'] and cfg['group'] < x.shape[3] else None)
    else:
        old = quant_per_channel(old, cfg['bits'], cfg['group'])
    return torch.cat([old, recent], dim=2)


def quantized_copy(cache, cfg):
    c = copy.deepcopy(cache)
    if cfg is None:
        return c
    for layer in c.layers:
        layer.keys = quantize_tensor(layer.keys, cfg['k'], cfg)
        layer.values = quantize_tensor(layer.values, cfg['v'], cfg)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=300, help='questions per language (same items in every language)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'],
                    help='weights and activations; bfloat16 is what serving systems run (the logits are always computed in 32 bits)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = os.path.basename(args.model.rstrip('/'))
    out = args.out or f'results/{name}_kv.jsonl'
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    data = {lang: load_belebele(lang) for lang in LANGS}
    idx = list(range(len(data['eng_Latn'])))
    random.Random(args.seed).shuffle(idx)
    idx = sorted(idx[:args.n])

    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r['lang'], r['i']))
    print(f'{len(done)} items already done', flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).eval()
    head = model.lm_head.weight.float()  # 32-bit logits: 16-bit logits are too coarse to rank four letters
    letters = [tok(' ' + c, add_special_tokens=False)['input_ids'] for c in 'ABCD']
    assert all(len(x) == 1 for x in letters), letters
    letters = [x[0] for x in letters]
    cfgm = model.config
    head_dim = getattr(cfgm, 'head_dim', None) or cfgm.hidden_size // cfgm.num_attention_heads
    kv_bytes_per_token_fp16 = 2 * cfgm.num_hidden_layers * cfgm.num_key_value_heads * head_dim * 2

    t0 = time.time(); count = 0
    with open(out, 'a') as f, torch.inference_mode():
        for i in idx:
            for lang in LANGS:
                if (lang, i) in done:
                    continue
                r = data[lang][i]
                ids = tok(prompt(r), return_tensors='pt')['input_ids']
                cache = model.model(ids[:, :-1], use_cache=True).past_key_values
                res, fp_logp = {}, None
                for cname, cfg in CONFIGS.items():
                    c = quantized_copy(cache, cfg)
                    hidden = model.model(ids[:, -1:], past_key_values=c, use_cache=True).last_hidden_state[0, -1]
                    logits = F.linear(hidden.float(), head)
                    logp = F.log_softmax(logits, -1)
                    p4 = F.softmax(logits[letters], -1)
                    entry = {'pred': int(p4.argmax()), 'p4': [round(float(v), 5) for v in p4]}
                    if cname == 'fp':
                        fp_logp = logp
                        entry['top1'] = int(logp.argmax())
                    else:
                        entry['kl'] = float((fp_logp.exp() * (fp_logp - logp)).sum())
                        entry['top1_same'] = bool(int(logp.argmax()) == res['fp']['top1'])
                        entry['tv'] = float(0.5 * (fp_logp.exp() - logp.exp()).abs().sum())
                    res[cname] = entry
                rec = {'lang': lang, 'i': i, 'n_tokens': int(ids.shape[1]), 'dtype': args.dtype,
                       'kv_bytes_fp16': int(ids.shape[1]) * kv_bytes_per_token_fp16,
                       'correct': int(r['correct_answer_num']) - 1, 'res': res}
                f.write(json.dumps(rec) + '\n'); f.flush()
                count += 1
                del cache, res
                gc.collect()
                if count % 10 == 0:
                    try:   # hand freed memory back to the system, so long runs do not creep up in memory
                        ctypes.CDLL('libc.so.6').malloc_trim(0)
                    except OSError:
                        pass
                if count % 20 == 0:
                    el = time.time() - t0
                    print(f'{count} done in {el / 60:.1f} min ({el / count:.1f} s per item)', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
