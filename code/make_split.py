"""Rebuild taiwan_group_split.csv (leakage-free split by ORIGINAL photo) from taiwan.7z.
Usage: python make_split.py taiwan.7z taiwan_group_split.csv
"""
import re
import sys

import pandas as pd
import py7zr
from sklearn.model_selection import train_test_split

src, out = sys.argv[1], sys.argv[2]
names = [n for n in py7zr.SevenZipFile(src).getnames()
         if n.startswith("taiwan/data augmentation/") and re.search(r"\.(jpe?g|png|bmp)$", n, re.I)]
suf = re.compile(r"_(mirror_vertical|mirror|change_90|change_180|change_270|hight|lower)$", re.I)
rows = []
for n in names:
    p = n.split("/"); stem = p[-1].rsplit(".", 1)[0]; m = suf.search(stem)
    rows.append(dict(path=n, cls=p[3], original_id=p[3] + "/" + suf.sub("", stem).lower(),
                     aug=(m.group(1).lower() if m else "original"), publisher_split=p[2]))
df = pd.DataFrame(rows)
g = df.drop_duplicates("original_id")[["original_id", "cls"]]
tr, tmp = train_test_split(g, test_size=0.30, stratify=g.cls, random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.cls, random_state=42)
lab = {**{o: "train" for o in tr.original_id}, **{o: "val" for o in va.original_id}, **{o: "test" for o in te.original_id}}
df["split"] = df.original_id.map(lab)
df.to_csv(out, index=False)
o = df[df.aug == "original"]
print(pd.crosstab(o.cls, o.split)[["train", "val", "test"]])
print("images:", len(df), "| originals:", g.shape[0])
