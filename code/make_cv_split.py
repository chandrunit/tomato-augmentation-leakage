"""Add 5-fold, photo-grouped, class-stratified CV columns cv0..cv4 to the split CSV.
In fold k: test = originals of fold k (original photos only);
           val  = 15% of the remaining originals (stratified), originals only;
           train = the rest + their 7 publisher augmentations.
Usage: python make_cv_split.py taiwan_group_split.csv taiwan_cv5.csv
"""
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
g = df.drop_duplicates("original_id")[["original_id", "cls"]].reset_index(drop=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k, (rest_idx, test_idx) in enumerate(skf.split(g, g.cls)):
    rest = g.iloc[rest_idx]
    tr, va = train_test_split(rest, test_size=0.15, stratify=rest.cls, random_state=42)
    lab = {**{o: "train" for o in tr.original_id}, **{o: "val" for o in va.original_id},
           **{o: "test" for o in g.iloc[test_idx].original_id}}
    df[f"cv{k}"] = df.original_id.map(lab)
    o = df[df.aug == "original"]
    print(f"fold {k}: train {(o[f'cv{k}'] == 'train').sum()} photos ({(df[f'cv{k}'] == 'train').sum()} imgs) | "
          f"val {(o[f'cv{k}'] == 'val').sum()} | test {(o[f'cv{k}'] == 'test').sum()}")
# every original photo is in exactly one test fold
o = df[df.aug == "original"]
assert ((o[[f"cv{k}" for k in range(5)]] == "test").sum(axis=1) == 1).all()
df.to_csv(out, index=False)
print("saved", out, "| photos tested once each:", len(o))
