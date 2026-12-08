"""Paper A: Taiwan multi-seed summary (leaky vs clean) for the models run with several seeds.
Pools each model's 5 fold test predictions per seed, then reports mean +/- SD across seeds,
inflation, and exact McNemar (Holm-corrected within each seed and split type).
Usage: python taiwan_seed_aggregate.py <dir> [<dir> ...] [--out taiwan_seeds_summary.json]
Searches the dirs recursively for <model>_<leak|cv><k>_seed<s>_test_preds.npz
"""
import argparse, glob, itertools, json, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", default="taiwan_seeds_summary.json")
a = ap.parse_args()
F = defaultdict(dict)  # (model, prefix, seed) -> {fold: path}
for d in a.dirs:
    for f in glob.glob(os.path.join(d, "**", "*_test_preds.npz"), recursive=True):
        m = re.match(r"(.+)_(leak|cv)(\d)_seed(\d+)_test_preds\.npz$", os.path.basename(f))
        if m: F[(m[1], m[2], int(m[4]))][int(m[3])] = f
P = {}
for key, fs in F.items():
    if len(fs) != 5: print("skip incomplete", key, sorted(fs)); continue
    d = [np.load(fs[k], allow_pickle=True) for k in range(5)]
    ids = np.concatenate([np.asarray(x["ids"]).astype(str) for x in d]); y = np.concatenate([x["y"] for x in d])
    p = np.concatenate([x["prob"].argmax(1) for x in d]); o = np.lexsort((y, ids))
    P[key] = (ids[o], y[o], p[o])
models = sorted({k[0] for k in P}); seeds = sorted({k[2] for k in P})
acc = lambda k: float((P[k][2] == P[k][1]).mean()) * 100
out = {"seeds": seeds, "models": {}, "mcnemar": {}}
print(f"Seeds found: {seeds}\n")
print(f"{'model':12s} {'leaky mean±SD':>16s} {'clean mean±SD':>16s} {'inflation mean±SD':>19s}  per-seed clean")
for m in models:
    L = [acc((m, "leak", s)) for s in seeds if (m, "leak", s) in P]; C = [acc((m, "cv", s)) for s in seeds if (m, "cv", s) in P]
    I = [acc((m, "leak", s)) - acc((m, "cv", s)) for s in seeds if (m, "leak", s) in P and (m, "cv", s) in P]
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
    out["models"][m] = dict(leaky=L, clean=C, inflation=I, leaky_mean=float(np.mean(L)) if L else None, leaky_sd=sd(L),
                            clean_mean=float(np.mean(C)) if C else None, clean_sd=sd(C), infl_mean=float(np.mean(I)) if I else None, infl_sd=sd(I))
    f = lambda v: f"{np.mean(v):6.2f} ± {sd(v):4.2f} (n={len(v)})" if v else "-"
    print(f"{m:12s} {f(L):>16s} {f(C):>16s} {f(I):>19s}  {[round(c, 2) for c in C]}")
print("\nExact McNemar, Holm-corrected within each seed x split (3 pairs for 3 models)")
for pre in ("leak", "cv"):
    for s in seeds:
        ms = [m for m in models if (m, pre, s) in P]; rows = []
        for m1, m2 in itertools.combinations(ms, 2):
            (i1, y1, p1), (i2, y2, p2) = P[(m1, pre, s)], P[(m2, pre, s)]
            assert (i1 == i2).all() and (y1 == y2).all(), f"test sets differ: {m1} {m2} {pre} {s}"
            r1, r2 = p1 == y1, p2 == y2; n01, n10 = int((r1 & ~r2).sum()), int((~r1 & r2).sum())
            rows.append([m1, m2, n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0])
        order = np.argsort([r[4] for r in rows]); k = len(rows); run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (k - rank) * rows[i][4])); rows[i].append(run)
        out["mcnemar"][f"{pre}_seed{s}"] = [dict(a=r[0], b=r[1], n01=r[2], n10=r[3], p=r[4], p_holm=r[5]) for r in rows]
        sig = sum(r[5] < 0.05 for r in rows)
        print(f"  {('LEAKY' if pre == 'leak' else 'CLEAN'):5s} seed {s}: {sig}/{len(rows)} significant | " +
              "; ".join(f"{r[0]} vs {r[1]} p_holm={r[5]:.3g}" for r in rows))
json.dump(out, open(a.out, "w"), indent=2); print("\nsaved", a.out)
