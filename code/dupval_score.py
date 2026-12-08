"""Paper A: score the human duplicate check.
Usage: python dupval_score.py dupval_key.csv dupval_answers_rater1.csv [dupval_answers_rater2.csv ...]

A pair counts as a human 'duplicate' when the answer is same_photo. A stricter variant also counts same_leaf.
Reports, per dataset:
  precision: share of our 'pos' pairs that humans call duplicates
  miss rate: share of 'hard' and 'rand' negatives that humans call duplicates
             (the hard rate is an upper-side estimate of what pHash misses near the threshold)
Also reports agreement between raters (Cohen's kappa, pairwise), plus Wilson 95% CIs.
"""
import itertools
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

key = pd.read_csv(sys.argv[1])
ans = pd.concat([pd.read_csv(f) for f in sys.argv[2:]])
ans = ans[ans.answer.notna() & (ans.answer != "")]
raters = sorted(ans.rater.unique())
print("raters:", raters, "| answers:", len(ans))
wide = ans.pivot_table(index="pair_id", columns="rater", values="answer", aggfunc="first")
for a, b in itertools.combinations(raters, 2):
    m = wide[[a, b]].dropna()
    print(f"kappa {a} vs {b}: {cohen_kappa_score(m[a], m[b]):.3f} (n={len(m)}, raw agreement {(m[a]==m[b]).mean():.1%})")


def majority(row, dup):
    v = [x for x in row.dropna() if x != "unsure"]
    if not v: return None
    return sum(x in dup for x in v) / len(v) > 0.5


def ci(k, n):
    if n:
        z = 1.96; c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
        w = z * ((k / n) * (1 - k / n) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
        lo, hi = c - w, c + w
    return f"{k}/{n} = {k/n:.1%} [{lo:.1%}, {hi:.1%}]" if n else "n/a"


for name, dup in (("same_photo only", {"same_photo"}), ("same_photo or same_leaf", {"same_photo", "same_leaf"})):
    print(f"\n=== human duplicate = {name} ===")
    lab = wide.apply(lambda r: majority(r, dup), axis=1).rename("human_dup")
    d = key.merge(lab, left_on="pair_id", right_index=True, how="left")
    unsure = d.human_dup.isna().sum()
    d = d[d.human_dup.notna()]
    for ds, g in d.groupby("dataset"):
        p = g[g.kind == "pos"]
        print(f"{ds}: precision {ci(int(p.human_dup.sum()), len(p))}")
        for r, gr in p.groupby("rule"):
            print(f"     rule {r:10s}: {ci(int(gr.human_dup.sum()), len(gr))}")
        for k in ("hard", "rand"):
            q = g[g.kind == k]
            print(f"   miss rate ({k}): {ci(int(q.human_dup.sum()), len(q))}")
    print(f"(pairs with no majority / all unsure: {unsure})")
    d.to_csv(f"dupval_scored_{'strict' if len(dup)==1 else 'loose'}.csv", index=False)
