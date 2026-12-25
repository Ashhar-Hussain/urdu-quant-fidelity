"""Join the KV-cache results with the no-passage check: does a quantized cache change answers only where the
model actually reads the passage? Prints a table and saves a JSON summary.

python kv/analyze_passage.py results/kv/qwen2.5-0.5b_kv.jsonl results/kv/qwen2.5-0.5b_nopassage.jsonl --out results/kv/passage_summary.json
"""
import argparse, json, random

NAMES = {'eng_Latn': 'English', 'urd_Arab': 'Urdu script', 'urd_Latn': 'Roman Urdu'}
CONFIGS = ['tok8', 'tok4', 'tok3', 'tok2', 'kivi4', 'kivi2']


def boot_ci(xs, reps=2000, seed=0):
    if not xs:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kv')
    ap.add_argument('nopassage')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    kv = {(r['lang'], r['i']): r for r in map(json.loads, open(args.kv))}
    nop = {(r['lang'], r['i']): r for r in map(json.loads, open(args.nopassage))}
    out = {}
    for lang, name in NAMES.items():
        keys = sorted(k for k in kv if k[0] == lang and k in nop)
        reads = [k for k in keys if kv[k]['res']['fp']['pred'] != nop[k]['pred']]
        ignores = [k for k in keys if k not in set(reads)]
        acc_with = sum(kv[k]['res']['fp']['pred'] == kv[k]['correct'] for k in keys) / len(keys)
        acc_without = sum(nop[k]['pred'] == kv[k]['correct'] for k in keys) / len(keys)
        tv = [0.5 * sum(abs(a - b) for a, b in zip(kv[k]['res']['fp']['p4'], nop[k]['p4'])) for k in keys]
        L = {'n': len(keys), 'reads_passage_share': len(reads) / len(keys), 'acc_with_passage': acc_with,
             'acc_without_passage': acc_without, 'mean_tv_passage': sum(tv) / len(tv), 'configs': {}}
        for c in CONFIGS:
            fl = lambda ks: [int(kv[k]['res'][c]['pred'] != kv[k]['res']['fp']['pred']) for k in ks]
            a, b = fl(reads), fl(ignores)
            L['configs'][c] = {'flip_reads': sum(a) / len(a) if a else None, 'flip_reads_ci': boot_ci(a),
                               'flip_ignores': sum(b) / len(b) if b else None, 'flip_ignores_ci': boot_ci(b),
                               'n_reads': len(a), 'n_ignores': len(b)}
        out[lang] = L
        print(f"{name:12s} n={L['n']}  answer changes without the passage: {L['reads_passage_share']:.1%}  "
              f"accuracy with {acc_with:.1%} / without {acc_without:.1%}  mean TV {L['mean_tv_passage']:.3f}")
        for c in CONFIGS:
            d = L['configs'][c]
            fr = 'n/a' if d['flip_reads'] is None else f"{d['flip_reads']:.1%}"
            fi = 'n/a' if d['flip_ignores'] is None else f"{d['flip_ignores']:.1%}"
            print(f"   {c:6s} flips where it reads the passage {fr:>6s} (n={d['n_reads']}), where it does not {fi:>6s} (n={d['n_ignores']})")
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=1)
        print('saved', args.out)


if __name__ == '__main__':
    main()
