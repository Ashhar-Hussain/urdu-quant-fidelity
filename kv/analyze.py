"""Summarise kv_urdu.py results: accuracy, flips, KL, confidence-matched flips, KV memory per item."""
import argparse, json, math
from collections import defaultdict

import numpy as np

LANGS = ['eng_Latn', 'urd_Arab', 'urd_Latn']
NAMES = {'eng_Latn': 'English', 'urd_Arab': 'Urdu script', 'urd_Latn': 'Roman Urdu'}
BINS = [0.0, 0.4, 0.55, 0.7, 0.85, 1.0001]


def boot_ci(x, B=2000, seed=0):
    r = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def mcnemar_p(b, c):
    # exact two-sided binomial test on the discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def mantel_haenszel(strata):
    # strata: list of (a, b, c, d) = (urdu flips, urdu stays, english flips, english stays)
    num = sum(a * d / (a + b + c + d) for a, b, c, d in strata if a + b + c + d)
    den = sum(b * c / (a + b + c + d) for a, b, c, d in strata if a + b + c + d)
    return float(num / den) if den else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.results)]
    by = defaultdict(dict)
    for r in recs:
        by[r['lang']][r['i']] = r
    common = sorted(set.intersection(*[set(by[l]) for l in LANGS]))
    cfgs = [c for c in recs[0]['res'] if c != 'fp']
    out = {'n_items': len(common), 'configs': cfgs, 'languages': {}}
    for lang in LANGS:
        rs = [by[lang][i] for i in common]
        y = np.array([r['correct'] for r in rs])
        fp = np.array([r['res']['fp']['pred'] for r in rs])
        conf = np.array([max(r['res']['fp']['p4']) for r in rs])
        L = {'name': NAMES[lang], 'mean_tokens': float(np.mean([r['n_tokens'] for r in rs])),
             'mean_kv_mb_fp16': float(np.mean([r['kv_bytes_fp16'] for r in rs]) / 1e6),
             'fp_acc': float(np.mean(fp == y)), 'fp_acc_ci': boot_ci(fp == y), 'mean_conf': float(conf.mean()),
             'conf_bin_share': [float(np.mean((conf >= lo) & (conf < hi))) for lo, hi in zip(BINS[:-1], BINS[1:])],
             'configs': {}}
        for c in cfgs:
            q = np.array([r['res'][c]['pred'] for r in rs])
            flips = q != fp
            only_fp = int(np.sum((fp == y) & (q != y))); only_q = int(np.sum((fp != y) & (q == y)))
            L['configs'][c] = {
                'acc': float(np.mean(q == y)), 'delta_acc': float(np.mean(q == y) - np.mean(fp == y)),
                'delta_acc_ci': boot_ci((q == y).astype(float) - (fp == y).astype(float)),
                'mcnemar_p': mcnemar_p(only_fp, only_q),
                'flip_rate': float(flips.mean()), 'flip_ci': boot_ci(flips),
                'mean_kl': float(np.mean([r['res'][c]['kl'] for r in rs])),
                'top1_agree': float(np.mean([r['res'][c]['top1_same'] for r in rs])),
                'flip_by_conf_bin': [float(flips[(conf >= lo) & (conf < hi)].mean()) if np.any((conf >= lo) & (conf < hi)) else None
                                     for lo, hi in zip(BINS[:-1], BINS[1:])],
                'n_by_conf_bin': [int(np.sum((conf >= lo) & (conf < hi))) for lo, hi in zip(BINS[:-1], BINS[1:])],
            }
        out['languages'][lang] = L
    # confidence-matched comparison with English
    eng = out['languages']['eng_Latn']
    for lang in ['urd_Arab', 'urd_Latn']:
        L = out['languages'][lang]
        for c in cfgs:
            fe, fl = eng['configs'][c]['flip_by_conf_bin'], L['configs'][c]['flip_by_conf_bin']
            exp, w = 0.0, 0.0
            for share, f in zip(L['conf_bin_share'], fe):
                if f is not None and share > 0:
                    exp += share * f; w += share
            L['configs'][c]['expected_flip_if_like_english'] = exp / w if w else None
            strata = []
            for k in range(len(BINS) - 1):
                nu, ne = L['configs'][c]['n_by_conf_bin'][k], eng['configs'][c]['n_by_conf_bin'][k]
                if nu and ne and fl[k] is not None and fe[k] is not None:
                    a = round(fl[k] * nu); cc = round(fe[k] * ne)
                    strata.append((a, nu - a, cc, ne - cc))
            L['configs'][c]['mh_odds_ratio_vs_english'] = mantel_haenszel(strata)
    path = args.out or args.results.replace('.jsonl', '_summary.json')
    json.dump(out, open(path, 'w'), indent=1)
    # short table
    print(f"items per language: {out['n_items']}")
    for lang in LANGS:
        L = out['languages'][lang]
        print(f"{L['name']:12s} tokens {L['mean_tokens']:.0f}  KV {L['mean_kv_mb_fp16']:.2f} MB  FP acc {L['fp_acc']:.3f}  conf {L['mean_conf']:.2f}")
        for c in cfgs:
            d = L['configs'][c]
            extra = ''
            if 'expected_flip_if_like_english' in d and d['expected_flip_if_like_english'] is not None:
                extra = f"  exp-like-Eng {d['expected_flip_if_like_english']:.3f}  MH-OR {d['mh_odds_ratio_vs_english']:.2f}"
            print(f"   {c:6s} acc {d['acc']:.3f} ({d['delta_acc']:+.3f}, p={d['mcnemar_p']:.3f})  flips {d['flip_rate']:.3f} "
                  f"[{d['flip_ci'][0]:.3f},{d['flip_ci'][1]:.3f}]  KL {d['mean_kl']:.4f}  top1 {d['top1_agree']:.3f}{extra}")
    print('saved', path)


if __name__ == '__main__':
    main()
