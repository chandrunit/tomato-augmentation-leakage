"""Paper A: LEAKY splits of Dataset II (Taiwan), to measure how much leakage inflates accuracy.
Adds to the clean split CSV:
  leak0..leak4 : image-level, class-stratified 5-fold CV over all 4,976 images, ignoring which
                 original photo each copy came from (the common - wrong - practice). In each fold,
                 15% of the remaining images (image-level) are validation.
  pub          : the publishers' own folders, as used in the original manuscript:
                 train = 'data augmentation/Train' (3,978 images); the 'Test' folder (998 images)
                 is split image-level in half into validation and test.
Usage: python make_leaky_split.py taiwan_group_split.csv taiwan_leaky.csv
"""
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

df = pd.read_csv(sys.argv[1]).reset_index(drop=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k, (rest, test) in enumerate(skf.split(df, df.cls)):
    r = df.iloc[rest]
    tr, va = train_test_split(r, test_size=0.15, stratify=r.cls, random_state=42)
    col = pd.Series("train", index=df.index)
    col[va.index] = "val"; col[df.index[test]] = "test"
    df[f"leak{k}"] = col
    # how many test images have a copy of the same original photo in the training set?
    tr_ids = set(df.loc[col == "train", "original_id"])
    te = df[col == "test"]
    print(f"leak{k}: train {(col=='train').sum()} | val {(col=='val').sum()} | test {len(te)} | "
          f"test images whose original photo is also in train: {te.original_id.isin(tr_ids).mean():.1%}")
pub_te = df[df.publisher_split == "Test"]
v, t = train_test_split(pub_te, test_size=0.5, stratify=pub_te.cls, random_state=42)
df["pub"] = "train"; df.loc[v.index, "pub"] = "val"; df.loc[t.index, "pub"] = "test"
tr_ids = set(df.loc[df.pub == "train", "original_id"])
print(f"pub: train {(df.pub=='train').sum()} | val {len(v)} | test {len(t)} | "
      f"test images whose original photo is also in train: {t.original_id.isin(tr_ids).mean():.1%}")
df.to_csv(sys.argv[2], index=False)
print("saved", sys.argv[2])
