"""Cross-dataset generalization on the 3 classes both datasets share
(bacterial spot, late blight, healthy).
  column 'd1_to_d2': train on Dataset I (PlantVillage, lab), validate on 10% of D1 groups,
                     test on the 314 original Dataset II (Taiwan) photos of those classes.
  column 'd2_to_d1': train on Dataset II (originals + publisher copies), validate on 10% of D2 photos,
                     test on all 5,627 Dataset I images of those classes.
Usage: python make_cross_split.py d1_groups.csv taiwan_group_split.csv cross.csv
(paths in the inputs must already be relative to the same data_root)
"""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

d1, d2, out = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3]
m1 = {"Tomato___Bacterial_spot": "bacterial_spot", "Tomato___Late_blight": "late_blight", "Tomato___healthy": "healthy"}
m2 = {"Bacterial spot": "bacterial_spot", "Late blight": "late_blight", "health": "healthy"}
d1 = d1[d1.cls.isin(m1)].assign(cls=lambda x: x.cls.map(m1), original_id=lambda x: "D1/" + x.original_id, source="D1")
d2 = d2[d2.cls.isin(m2)].assign(cls=lambda x: x.cls.map(m2), original_id=lambda x: "D2/" + x.original_id, source="D2")
d2 = d2[["path", "cls", "original_id", "aug", "source"]]
d1 = d1[["path", "cls", "original_id", "aug", "source"]]


def val_ids(df):
    g = df.drop_duplicates("original_id")
    _, va = train_test_split(g, test_size=0.10, stratify=g.cls, random_state=42)
    return set(va.original_id)


v1, v2 = val_ids(d1), val_ids(d2)
df = pd.concat([d1, d2], ignore_index=True)
is1 = df.source == "D1"
df["d1_to_d2"] = "unused"
df.loc[is1, "d1_to_d2"] = df.loc[is1, "original_id"].map(lambda o: "val" if o in v1 else "train")
df.loc[~is1, "d1_to_d2"] = "test"          # trainer keeps only aug=='original' for test
df["d2_to_d1"] = "unused"
df.loc[~is1, "d2_to_d1"] = df.loc[~is1, "original_id"].map(lambda o: "val" if o in v2 else "train")
df.loc[is1, "d2_to_d1"] = "test"
df.to_csv(out, index=False)
o = df[df.aug == "original"]
for c in ["d1_to_d2", "d2_to_d1"]:
    print(c, "\n", pd.crosstab(o.cls, o[c]), "\n")
