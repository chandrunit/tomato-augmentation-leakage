"""Paper A: summarise leaky vs clean results for one external dataset.
Usage: python ext_aggregate.py results npd_splits.csv NPD
For each model and seed it reports accuracy and macro-F1 in 3 settings:
  off        : official (leaky) split, full official test set
  off_unseen : same model and predictions, only the official-test images whose original photo is NOT in train
  grp        : clean group-aware split (retrained)
"""
import glob
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R, CSV, NAME = sys.argv[1:4]
df = pd.read_csv(CSV)
seen = set(df.original_id[df.off == "train"])
leaky_paths = set(df.path[(df.off == "test") & df.original_id.isin(seen)])
rows = []
for f in sorted(glob.glob(f"{R}/*_test_preds.npz")):
    tag = f.split("/")[-1].replace("_test_preds.npz", "")
    model, col, seed = tag.rsplit("_", 2)
    d = np.load(f, allow_pickle=True)
    y, p, paths = d["y"], d["prob"].argmax(1), [str(x) for x in d["paths"]]
    rows.append(dict(model=model, setting=col, seed=seed, n=len(y), acc=(y == p).mean(),
                     f1=f1_score(y, p, average="macro")))
    if col == "off":
        m = np.array([q not in leaky_paths for q in paths])
        rows.append(dict(model=model, setting="off_unseen", seed=seed, n=int(m.sum()), acc=(y[m] == p[m]).mean(),
                         f1=f1_score(y[m], p[m], average="macro")))
r = pd.DataFrame(rows)
r.to_csv(f"{R}/{NAME}_all_runs.csv", index=False)
g = r.groupby(["model", "setting"]).agg(acc=("acc", "mean"), sd=("acc", "std"), f1=("f1", "mean"),
                                         n=("n", "first"), seeds=("seed", "count")).reset_index()
t = g.pivot(index="model", columns="setting", values="acc") * 100
t["inflation_off_minus_grp"] = t["off"] - t["grp"]
print(f"\n{NAME}: accuracy % (mean over seeds)")
print(f"official test leak rate: {len(leaky_paths)}/{(df.off=='test').sum()} = "
      f"{len(leaky_paths)/(df.off=='test').sum():.1%}")
print(t.round(2).to_string())
print("\ndetail:\n", g.round(4).to_string(index=False))
json.dump(dict(table=t.round(3).reset_index().to_dict("records"), detail=g.round(5).to_dict("records")),
          open(f"{R}/{NAME}_summary.json", "w"), indent=1, default=float)
