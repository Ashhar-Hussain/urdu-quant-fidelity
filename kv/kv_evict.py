"""Dropping cached tokens against rounding them: KV-cache eviction in English, Urdu script and Roman Urdu.

Same set-up as kv_urdu.py: the prompt is run once except its last token, its cache is changed, and the last token
reads the answer letter from the changed cache. Here the cache keeps only some of its tokens:

  stream_*  StreamingLLM-style: the first 4 tokens (attention sinks) and the most recent ones.
  snap_*    SnapKV-style: the last 16 prompt tokens are an observation window; their attention, summed over the
            window and over the query heads that share a key-value head and smoothed with a max-pool of width 7,
            picks the other tokens to keep, separately for every layer and key-value head.

Two budgets: 25% of the prompt (*_p25), the same share for every language, and a fixed 128 tokens (*_t128),
which takes a larger share from longer prompts. The two KIVI-style quantized caches of kv_urdu.py (4 and 2 bits)
run on the same questions for comparison. The last token keeps its true position, so only the cache content
changes. Results are appended one question at a time, so a stopped run resumes.

python kv/kv_evict.py --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --n 300 --out results/kv/qwen2.5-1.5b_evict.jsonl
"""
import argparse, ctypes, gc, json, os, random, sys, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_urdu import CONFIGS as QUANT, LANGS, load_belebele, prompt, quantize_tensor  # noqa: E402

SINKS, WINDOW, POOL = 4, 16, 7
EVICT = {'stream_p25': ('stream', 0.25), 'snap_p25': ('snap', 0.25),
         'stream_t128': ('stream', 128), 'snap_t128': ('snap', 128)}
QCOMP = ['kivi4', 'kivi2']


def budget_of(b, t):
    return max(SINKS + WINDOW, int(round(b * t)) if isinstance(b, float) else int(b))


def keep_stream(t, k):
    """Indices kept by StreamingLLM: SINKS first tokens and the k - SINKS most recent ones."""
    if k >= t:
        return torch.arange(t)
    return torch.cat([torch.arange(SINKS), torch.arange(t - (k - SINKS), t)])


def keep_snap(attn, k, group):
    """attn: [q_heads, t, t] attention of one layer. Returns kept indices per key-value head, [kv_heads, k]."""
    t = attn.shape[-1]
    if k >= t:
        return None
    votes = attn[:, -WINDOW:, :t - WINDOW].float().sum(1)                    # [q_heads, t - WINDOW]
    votes = votes.view(-1, group, t - WINDOW).sum(1)                          # [kv_heads, t - WINDOW]
    votes = F.max_pool1d(votes[:, None], POOL, stride=1, padding=POOL // 2)[:, 0]
    top = votes.topk(k - WINDOW, dim=-1).indices.sort(-1).values
    win = torch.arange(t - WINDOW, t).expand(top.shape[0], WINDOW)
    return torch.cat([top, win], -1)


def build_cache(layers):
    c = DynamicCache()
    for li, (k, v) in enumerate(layers):
        c.update(k, v, li)
    return c


def logits_from(model, head_w, last_id, layers, pos):
    c = build_cache(layers)
    out = model.model(last_id, past_key_values=c, use_cache=True, position_ids=torch.tensor([[pos]]))
    return F.linear(out.last_hidden_state[0, -1].float(), head_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'])
    ap.add_argument('--check', action='store_true', help='run the two correctness checks on 2 questions and stop')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = os.path.basename(args.model.rstrip('/'))
    out = args.out or f'results/{name}_evict.jsonl'
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    data = {lang: load_belebele(lang) for lang in LANGS}
    idx = list(range(len(data['eng_Latn'])))
    random.Random(args.seed).shuffle(idx)
    idx = sorted(idx[:args.n])
    done = set()
    if os.path.exists(out) and not args.check:
        for l in open(out):
            r = json.loads(l)
            done.add((r['lang'], r['i']))
    print(f'{len(done)} items already done', flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # eager attention, so that the prefill returns its attention weights for the SnapKV-style choice
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                 attn_implementation='eager').eval()
    head_w = model.lm_head.weight.float()
    letters = [tok(' ' + c, add_special_tokens=False)['input_ids'][0] for c in 'ABCD']
    group = model.config.num_attention_heads // model.config.num_key_value_heads

    t0, count = time.time(), 0
    with open(out if not args.check else os.devnull, 'a') as f, torch.inference_mode():
        for i in idx[:2] if args.check else idx:
            for lang in LANGS:
                if (lang, i) in done:
                    continue
                r = data[lang][i]
                ids = tok(prompt(r), return_tensors='pt')['input_ids']
                t = ids.shape[1] - 1
                pre = model.model(ids[:, :-1], use_cache=True, output_attentions=True)
                full = [(l.keys, l.values) for l in pre.past_key_values.layers]
                attns = [a[0] for a in pre.attentions]
                del pre
                last = ids[:, -1:]
                fp_logits = logits_from(model, head_w, last, full, t)
                if args.check:
                    ref = model(ids).logits[0, -1].float()
                    ref_logp, fp_logp = F.log_softmax(ref, -1), F.log_softmax(fp_logits, -1)
                    print(lang, i, 'rebuilt cache vs one pass, KL', float((ref_logp.exp() * (ref_logp - fp_logp)).sum()))
                    wrong = F.log_softmax(logits_from(model, head_w, last, full, t - 5), -1)
                    print(lang, i, 'wrong position (t-5), KL', float((fp_logp.exp() * (fp_logp - wrong)).sum()))
                    continue
                fp_logp = F.log_softmax(fp_logits, -1)
                p4 = F.softmax(fp_logits[letters], -1)
                res = {'fp': {'pred': int(p4.argmax()), 'p4': [round(float(v), 5) for v in p4],
                              'top1': int(fp_logp.argmax())}}
                def variants():
                    """Each reduced cache in turn, so only one is held in memory at a time."""
                    for cname, (kind, b) in EVICT.items():
                        k = budget_of(b, t)
                        if kind == 'stream':
                            keep = keep_stream(t, k)
                            layers = [(kk[:, :, keep], vv[:, :, keep]) for kk, vv in full]
                        else:
                            layers = []
                            for (kk, vv), a in zip(full, attns):
                                sel = keep_snap(a, k, group)
                                if sel is None:
                                    layers.append((kk, vv))
                                else:
                                    g = sel[None, :, :, None].expand(1, -1, -1, kk.shape[-1])
                                    layers.append((kk.gather(2, g), vv.gather(2, g)))
                        yield cname, layers, min(k, t)
                    for cname in QCOMP:
                        cfg = QUANT[cname]
                        yield cname, [(quantize_tensor(kk, cfg['k'], cfg), quantize_tensor(vv, cfg['v'], cfg))
                                      for kk, vv in full], t
                for cname, layers, kept in variants():
                    logits = logits_from(model, head_w, last, layers, t)
                    logp = F.log_softmax(logits, -1)
                    q4 = F.softmax(logits[letters], -1)
                    res[cname] = {'pred': int(q4.argmax()), 'p4': [round(float(v), 5) for v in q4],
                                  'kl': float((fp_logp.exp() * (fp_logp - logp)).sum()),
                                  'tv': float(0.5 * (fp_logp.exp() - logp.exp()).abs().sum()),
                                  'top1_same': bool(int(logp.argmax()) == res['fp']['top1']),
                                  'kept': int(kept), 'kept_share': round(kept / t, 4)}
                rec = {'lang': lang, 'i': i, 'n_tokens': int(ids.shape[1]), 'dtype': args.dtype,
                       'correct': int(r['correct_answer_num']) - 1, 'res': res}
                f.write(json.dumps(rec) + '\n'); f.flush()
                count += 1
                del full, attns, res, layers
                gc.collect()
                if True:   # every item: hand freed memory back, so the model's weights stay in the page cache
                    try:
                        ctypes.CDLL('libc.so.6').malloc_trim(0)
                    except OSError:
                        pass
                if count % 20 == 0:
                    el = time.time() - t0
                    print(f'{count} done in {el / 60:.1f} min ({el / count:.1f} s per item)', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
