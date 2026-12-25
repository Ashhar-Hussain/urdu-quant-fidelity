"""Remove the model's habit of picking one letter, then count changed answers again.

A small model may answer "A" to most Urdu questions whatever they say, and an answer that
never moves cannot be changed by a noisy cache. Dividing each answer's letter probabilities
by the average for that language and cache setting (leave-one-out) takes that habit out, so
the languages can be compared on answers that depend on the question. Answers are then also
compared at equal margin (how far the chosen letter is ahead of the next one after removing
the habit), with a Mantel-Haenszel odds ratio of Urdu against English across margin bins and
a bootstrap over questions.

python kv/analyze_calibrated.py results/kv/<model>_kv.jsonl [--out results/kv/<model>_calibrated_summary.json]
"""
import argparse
import collections
import json
import math
import random

LANGS = [("eng_Latn", "English"), ("urd_Arab", "Urdu script"), ("urd_Latn", "Roman Urdu")]
CFGS = ["tok8", "tok4", "tok3", "tok2", "kivi4", "kivi2"]


def argmax(v):
    return max(range(len(v)), key=lambda k: v[k])


def calibrated(rows, cfg):
    """Letter probabilities divided by the leave-one-out average for this language and setting."""
    n = len(rows)
    tot = [sum(r["res"][cfg]["p4"][k] for r in rows) for k in range(4)]
    out = []
    for r in rows:
        p = r["res"][cfg]["p4"]
        q = [p[k] / ((tot[k] - p[k]) / (n - 1)) for k in range(4)]
        s = sum(q)
        out.append([x / s for x in q])
    return out


def margin(q):
    a, b = sorted(q, reverse=True)[:2]
    return a - b


def entropy(preds):
    c = collections.Counter(preds)
    n = len(preds)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def mh_or(strata):
    """strata: list of (urdu_flips, urdu_kept, eng_flips, eng_kept)."""
    num = den = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n:
            num += a * d / n
            den += b * c / n
    return num / den if den else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kv")
    ap.add_argument("--out")
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.kv)]
    by = {lg: {r["i"]: r for r in recs if r["lang"] == lg} for lg, _ in LANGS}
    common = sorted(set.intersection(*(set(v) for v in by.values() if v)))
    rows = {lg: [by[lg][i] for i in common] for lg, _ in LANGS if by[lg]}
    gold = {lg: [r["correct"] for r in rows[lg]] for lg in rows}
    q_fp = {lg: calibrated(rows[lg], "fp") for lg in rows}
    pred_fp = {lg: [argmax(q) for q in q_fp[lg]] for lg in rows}
    marg = {lg: [margin(q) for q in q_fp[lg]] for lg in rows}
    pooled = sorted(m for lg in rows for m in marg[lg])
    edges = [pooled[int(len(pooled) * k / a.bins)] for k in range(1, a.bins)]

    def bin_of(m):
        return sum(m >= e for e in edges)

    summary = {"n_questions": len(common), "margin_bin_edges": edges, "languages": {}}
    flips = {}
    for lg, name in LANGS:
        if lg not in rows:
            continue
        raw_fp = [r["res"]["fp"]["pred"] for r in rows[lg]]
        top = collections.Counter(raw_fp).most_common(1)[0]
        acc_raw = sum(p == g for p, g in zip(raw_fp, gold[lg])) / len(common)
        acc_cal = sum(p == g for p, g in zip(pred_fp[lg], gold[lg])) / len(common)
        s = {"most_common_letter": "ABCD"[top[0]], "most_common_letter_share": top[1] / len(common),
             "letter_entropy_bits_raw": entropy(raw_fp), "letter_entropy_bits_calibrated": entropy(pred_fp[lg]),
             "acc_raw": acc_raw, "acc_calibrated": acc_cal,
             "median_margin_calibrated": sorted(marg[lg])[len(common) // 2], "configs": {}}
        print(f"{name:12s} n={len(common)}  '{s['most_common_letter']}' for {s['most_common_letter_share']:.0%} of answers  "
              f"letter entropy {s['letter_entropy_bits_raw']:.2f} -> {s['letter_entropy_bits_calibrated']:.2f} bits  "
              f"accuracy {acc_raw:.3f} -> {acc_cal:.3f}  median margin {s['median_margin_calibrated']:.3f}")
        flips[lg] = {}
        for cfg in CFGS:
            if cfg not in rows[lg][0]["res"]:
                continue
            raw_q = [r["res"][cfg]["pred"] for r in rows[lg]]
            cal_q = [argmax(q) for q in calibrated(rows[lg], cfg)]
            f_raw = [int(x != y) for x, y in zip(raw_fp, raw_q)]
            f_cal = [int(x != y) for x, y in zip(pred_fp[lg], cal_q)]
            flips[lg][cfg] = f_cal
            acc_q = sum(p == g for p, g in zip(cal_q, gold[lg])) / len(common)
            acc_q_raw = sum(p == g for p, g in zip(raw_q, gold[lg])) / len(common)
            s["configs"][cfg] = {"flips_raw": sum(f_raw) / len(common), "flips_calibrated": sum(f_cal) / len(common),
                                 "acc_raw": acc_q_raw, "acc_calibrated": acc_q}
        summary["languages"][lg] = s

    rng = random.Random(0)
    n = len(common)
    for lg, name in LANGS[1:]:
        if lg not in rows:
            continue
        print(f"{name} against English, after removing the letter habit (95% bootstrap intervals over questions):")
        for cfg in CFGS:
            if cfg not in flips[lg]:
                continue
            fu, fe = flips[lg][cfg], flips["eng_Latn"][cfg]
            bu = [bin_of(m) for m in marg[lg]]
            be = [bin_of(m) for m in marg["eng_Latn"]]

            def stats(sample):
                st = [[0, 0, 0, 0] for _ in range(a.bins)]
                for j in sample:
                    st[bu[j]][0 if fu[j] else 1] += 1
                    st[be[j]][2 if fe[j] else 3] += 1
                du = sum(fu[j] for j in sample) / len(sample)
                de = sum(fe[j] for j in sample) / len(sample)
                return du - de, mh_or(st)

            diff, orr = stats(range(n))
            boots = [stats([rng.randrange(n) for _ in range(n)]) for _ in range(a.boot)]
            dl, dh = sorted(b[0] for b in boots)[int(0.025 * a.boot)], sorted(b[0] for b in boots)[int(0.975 * a.boot)]
            ors = sorted(b[1] for b in boots)
            ol, oh = ors[int(0.025 * a.boot)], ors[int(0.975 * a.boot)]
            # no changed English answer at all: the odds ratio is not defined
            orr, ol, oh = [x if math.isfinite(x) else None for x in (orr, ol, oh)]
            if orr is None:
                ol = oh = None
            summary["languages"][lg]["configs"][cfg].update(
                {"diff_vs_english": diff, "diff_ci": [dl, dh], "mh_or_margin_matched": orr, "mh_or_ci": [ol, oh]})
            su = summary["languages"][lg]["configs"][cfg]
            print(f"   {cfg:6s} changed answers {summary['languages']['eng_Latn']['configs'][cfg]['flips_calibrated']:6.1%} English, "
                  f"{su['flips_calibrated']:6.1%} {name}  (raw {summary['languages']['eng_Latn']['configs'][cfg]['flips_raw']:.1%} / {su['flips_raw']:.1%})  "
                  f"difference {diff:+.1%} [{dl:+.1%}, {dh:+.1%}]   margin-matched odds ratio "
                  + (f"{orr:.2f} [{ol:.2f}, {oh:.2f}]" if orr is not None and ol is not None and oh is not None
                     else "not defined (no English answer changed)" if orr is None else f"{orr:.2f} [interval not defined]"))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
