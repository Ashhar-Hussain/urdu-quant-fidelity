"""Summarise numerics_check.py: how often two arithmetic setups give a different unquantized answer to the same
question, and how close to a tie those questions were.

python kv/analyze_numerics.py results/kv/qwen2.5-1.5b_numerics.jsonl --out results/kv/qwen2.5-1.5b_numerics_summary.json
"""
import argparse
import itertools
import json
import statistics as st

LANGS = [("eng_Latn", "English"), ("urd_Arab", "Urdu script"), ("urd_Latn", "Roman Urdu")]


def margin(p4):
    a, b = sorted(p4, reverse=True)[:2]
    return a - b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("numerics")
    ap.add_argument("--out")
    a = ap.parse_args()
    by = {}
    for line in open(a.numerics):
        r = json.loads(line)
        by.setdefault(f"{r['dtype']}_{r['attn']}", {})[(r["lang"], r["i"])] = r
    setups = sorted(by)
    out = {"setups": setups, "pairs": {}}
    for s1, s2 in itertools.combinations(setups, 2):
        res = {}
        for lg, name in LANGS:
            keys = sorted(k for k in by[s1] if k[0] == lg and k in by[s2])
            if not keys:
                continue
            diff = [k for k in keys if by[s1][k]["pred"] != by[s2][k]["pred"]]
            margins = [margin(by[s1][k]["p4"]) for k in keys]
            res[lg] = {
                "n": len(keys),
                "answers_differ": len(diff) / len(keys),
                "accuracy": {s: sum(by[s][k]["pred"] == by[s][k]["correct"] for k in keys) / len(keys) for s in (s1, s2)},
                "median_margin_all": st.median(margins),
                "median_margin_differing": st.median(margin(by[s1][k]["p4"]) for k in diff) if diff else None,
                "max_margin_differing": max(margin(by[s1][k]["p4"]) for k in diff) if diff else None,
                "median_max_abs_dp": st.median(max(abs(x - y) for x, y in zip(by[s1][k]["p4"], by[s2][k]["p4"])) for k in keys),
            }
            print(f"{s1} against {s2}, {name:11s}: {len(diff):3d} of {len(keys)} answers differ ({100 * len(diff) / len(keys):.0f}%); "
                  f"median margin {res[lg]['median_margin_all']:.3f} overall, "
                  f"{res[lg]['median_margin_differing'] if diff else float('nan'):.3f} where they differ; "
                  f"accuracy {100 * res[lg]['accuracy'][s1]:.0f}% and {100 * res[lg]['accuracy'][s2]:.0f}%")
        out["pairs"][f"{s1}_vs_{s2}"] = res
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
