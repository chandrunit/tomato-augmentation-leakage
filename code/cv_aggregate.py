"""Pool 5-fold CV test predictions (each photo tested once) and compare models.
Usage: python cv_aggregate.py <results_dir> [<results_dir2> ...] [--ref tomswinnet]
Looks for <model>_cv<k>_seed<s>_test_preds.npz in all given folders.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from train_tomswinnet import bootstrap_ci, metrics, wilson

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="*", default=["results"])
ap.add_argument("--ref", default="tomswinnet")
ap.add_argument("--out", default=None)
ap.add_argument("--prefix", default="cv", help="split column prefix: cv (clean) or leak (leaky)")
a = ap.parse_args()

files = defaultdict(list)
for d in a.dirs:
    for f in glob.glob(os.path.join(d, "**", f"*_{a.prefix}[0-9]_seed*_test_preds.npz"), recursive=True):
        m = re.match(rf"(.+)_{a.prefix}(\d)_seed(\d+)_test_preds\.npz", os.path.basename(f))
        files[m.group(1)].append(f)


def pooled(fs):
    d = [np.load(f, allow_pickle=True) for f in sorted(fs)]
    ids = np.concatenate([x["ids"] for x in d]); y = np.concatenate([x["y"] for x in d])
    prob = np.concatenate([x["prob"] for x in d])
    fold_acc = [float((x["prob"].argmax(1) == x["y"]).mean()) for x in d]
    o = np.argsort(ids, kind="stable")
    return ids[o], y[o], prob[o], fold_acc


P = {}
for m, fs in sorted(files.items()):
    if len(fs) != 5:
        print(f"skip {m}: {len(fs)} folds found (need 5)")
        continue
    P[m] = pooled(fs)
assert P, "no complete 5-fold model found"
ids0 = next(iter(P.values()))[0]
if len(set(ids0)) != len(ids0):  # Dataset I: id = duplicate-group id; a group's images share it
    print(f"note: {len(ids0)} test images in {len(set(ids0))} duplicate groups (each group tested once)")
for m in P:
    assert (P[m][0] == ids0).all(), f"{m}: different photo set"
k = int(max(p[1].max() for p in P.values())) + 1
out = {"n_test": int(len(ids0))}
print(f"Pooled 5-fold CV, n = {len(ids0)} test photos (each tested once)\n")
print(f"{'model':11s} {'acc':>7s} {'Wilson95':>17s} {'fold mean±SD':>15s} {'F1':>6s} {'kappa':>6s} {'MCC':>6s} {'AUC':>6s} {'Gmean':>6s}")
for m, (_, y, prob, fa) in P.items():
    p = prob.argmax(1)
    met = metrics(y, p, prob, k); ci = bootstrap_ci(y, p, prob, k, n=1000); wl = wilson(int((p == y).sum()), len(y))
    out[m] = dict(pooled={q: float(v) for q, v in met.items()}, bootstrap_ci95=ci, accuracy_wilson95=wl,
                  fold_acc=fa, fold_mean=float(np.mean(fa)), fold_sd=float(np.std(fa, ddof=1)))
    print(f"{m:11s} {met['accuracy']:7.4f} [{wl[0]:.4f},{wl[1]:.4f}] {np.mean(fa):7.4f}±{np.std(fa, ddof=1):.4f} "
          f"{met['f1']:6.4f} {met['kappa']:6.4f} {met['mcc']:6.4f} {met['auc']:6.4f} {met['gmean']:6.4f}")
if a.ref in P:
    print(f"\nExact McNemar, {a.ref} vs others (n01 = {a.ref} right & other wrong):")
    r = P[a.ref][2].argmax(1) == P[a.ref][1]
    out["mcnemar"] = {}
    for m in P:
        if m == a.ref:
            continue
        b = P[m][2].argmax(1) == P[m][1]
        n01, n10 = int((r & ~b).sum()), int((~r & b).sum())
        pv = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        out["mcnemar"][m] = dict(n01=n01, n10=n10, p=float(pv))
        print(f"  vs {m:10s}: n01 = {n01:4d}, n10 = {n10:4d}, p = {pv:.4g}")
path = a.out or os.path.join(a.dirs[0], "cv_summary.json")
json.dump(out, open(path, "w"), indent=2, default=float)
print(f"\nsaved {path}")
