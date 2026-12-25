"""Summarise kv_evict.py: changed answers, accuracy, share of the cache kept and KL divergence, per language,
then the equal-margin comparison of Urdu against English from analyze_calibrated.py.

python kv/analyze_evict.py results/kv/<model>_evict.jsonl --out results/kv/<model>_evict_summary.json
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_calibrated as ac  # noqa: E402

LANGS = [("eng_Latn", "English"), ("urd_Arab", "Urdu script"), ("urd_Latn", "Roman Urdu")]
CFGS = ["stream_p25", "snap_p25", "stream_t128", "snap_t128", "kivi4", "kivi2"]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evict")
    ap.add_argument("--out")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.evict)]
    by = {lg: {r["i"]: r for r in recs if r["lang"] == lg} for lg, _ in LANGS}
    common = sorted(set.intersection(*(set(v) for v in by.values())))
    out = {"n_questions": len(common), "languages": {}}
    for lg, name in LANGS:
        rows = [by[lg][i] for i in common]
        fp = [r["res"]["fp"]["pred"] for r in rows]
        gold = [r["correct"] for r in rows]
        acc_fp = sum(p == g for p, g in zip(fp, gold)) / len(rows)
        s = {"acc_fp": acc_fp, "mean_prompt_tokens": sum(r["n_tokens"] for r in rows) / len(rows), "configs": {}}
        print(f"{name:12s} n={len(rows)} accuracy {acc_fp:.3f}, prompt {s['mean_prompt_tokens']:.0f} tokens")
        for cfg in CFGS:
            pr = [r["res"][cfg]["pred"] for r in rows]
            flips = sum(x != y for x, y in zip(fp, pr)) / len(rows)
            acc = sum(p == g for p, g in zip(pr, gold)) / len(rows)
            b = sum(x == g and y != g for x, y, g in zip(fp, pr, gold))
            c = sum(x != g and y == g for x, y, g in zip(fp, pr, gold))
            kept = sum(r["res"][cfg]["kept_share"] for r in rows) / len(rows)
            kl = sum(r["res"][cfg]["kl"] for r in rows) / len(rows)
            s["configs"][cfg] = {"flips": flips, "acc": acc, "acc_delta": acc - acc_fp, "mcnemar_p": mcnemar_exact(b, c),
                                 "mean_kept_share": kept, "mean_kl": kl}
            print(f"   {cfg:11s} kept {kept:6.1%} of tokens   changed {flips:6.1%}   accuracy {acc:.3f} ({acc - acc_fp:+.3f}, "
                  f"p={mcnemar_exact(b, c):.3g})   KL {kl:.3f}")
        out["languages"][lg] = s
    # equal-margin odds ratios of Urdu against English (letter habit removed), reusing analyze_calibrated
    ac.CFGS = CFGS
    tmp = (a.out or a.evict) + ".calibrated.json"
    sys.argv = ["analyze_calibrated.py", a.evict, "--out", tmp]
    ac.main()
    cal = json.load(open(tmp))
    os.remove(tmp)
    for lg, _ in LANGS[1:]:
        for cfg in CFGS:
            c = cal["languages"][lg]["configs"][cfg]
            out["languages"][lg]["configs"][cfg].update({k: c.get(k) for k in ("flips_calibrated", "mh_or_margin_matched", "mh_or_ci")})
    for cfg in CFGS:
        out["languages"]["eng_Latn"]["configs"][cfg]["flips_calibrated"] = cal["languages"]["eng_Latn"]["configs"][cfg]["flips_calibrated"]
    for lg, _ in LANGS:
        out["languages"][lg]["median_margin_calibrated"] = cal["languages"][lg]["median_margin_calibrated"]
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
