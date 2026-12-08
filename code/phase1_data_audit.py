"""
TomSwinNet - Phase 1 data audit
--------------------------------
1. Counts images per class (for an exact Table 1).
2. Finds exact duplicates (MD5) and near-duplicates (perceptual hash).
3. Builds a leakage-safe, stratified 70:15:15 split: duplicate/near-duplicate
   images are kept in the SAME split (group-aware), so nothing leaks.
4. Writes: counts_<name>.csv, duplicates_<name>.csv, split_<name>.csv,
   table1_<name>.csv  (ready for the paper)

Expected folder layout (one sub-folder per class):
    dataset_root/
        Tomato___Bacterial_spot/  img1.jpg ...
        Tomato___healthy/         ...

Usage (Kaggle / local):
    pip install imagehash pillow pandas scikit-learn
    python phase1_data_audit.py --root /path/to/DatasetI --name D1
    python phase1_data_audit.py --root /path/to/DatasetII --name D2 --hamming 4

Optional: if you ALREADY have train/val/test folders, run with --existing
    python phase1_data_audit.py --root /path/to/split_root --name D1 --existing
    (root contains train/ val/ test/, each with class sub-folders) to check
    for leakage across your current split.
"""
import argparse
import hashlib
import os
from collections import defaultdict

import imagehash
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root, existing=False):
    rows = []
    splits = ["train", "val", "test"] if existing else [None]
    for sp in splits:
        base = os.path.join(root, sp) if sp else root
        if not os.path.isdir(base):
            if sp == "val" and os.path.isdir(os.path.join(root, "valid")):
                base = os.path.join(root, "valid")
            else:
                continue
        for cls in sorted(os.listdir(base)):
            cdir = os.path.join(base, cls)
            if not os.path.isdir(cdir):
                continue
            for f in sorted(os.listdir(cdir)):
                if os.path.splitext(f)[1].lower() in EXTS:
                    rows.append({"path": os.path.join(cdir, f), "cls": cls, "split": sp})
    return pd.DataFrame(rows)


def hash_images(df):
    md5s, phs, bad = [], [], []
    for p in df["path"]:
        try:
            with open(p, "rb") as fh:
                md5s.append(hashlib.md5(fh.read()).hexdigest())
            with Image.open(p) as im:
                im = im.convert("RGB")
                # rotation/mirror-invariant hash: minimum pHash over the 8
                # dihedral transforms (catches 90/180/270 rotations + flips,
                # e.g. the offline-augmented Taiwan tomato dataset)
                variants = [im, im.transpose(Image.FLIP_LEFT_RIGHT)]
                variants = [v.rotate(a, expand=True) for v in variants for a in (0, 90, 180, 270)]
                phs.append(min((imagehash.phash(v) for v in variants), key=lambda h: str(h)))
        except Exception as e:  # corrupt file
            md5s.append(None); phs.append(None); bad.append((p, str(e)))
    df = df.assign(md5=md5s, phash=phs)
    return df, bad


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def find_groups(df, hamming):
    """Group exact + near duplicates. Near-dup search is bucketed by the
    first 16 bits of the hash (BK-tree free, fast enough for ~20k images)."""
    n = len(df)
    uf = UnionFind(n)
    pairs = []
    by_md5 = defaultdict(list)
    for i, m in enumerate(df["md5"]):
        if m:
            by_md5[m].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            uf.union(idx[0], j); pairs.append((idx[0], j, 0, "exact"))
    if hamming > 0:
        hashes = list(df["phash"])
        # multi-index buckets over 4 hash quarters (pigeonhole: if distance
        # <= 3, at least one 16-bit quarter is identical)
        bits = [None if h is None else int(str(h), 16) for h in hashes]
        seen = set()
        for q in range(4):
            buckets = defaultdict(list)
            for i, b in enumerate(bits):
                if b is not None:
                    buckets[(b >> (16 * q)) & 0xFFFF].append(i)
            for idx in buckets.values():
                if len(idx) > 500:  # degenerate bucket, skip
                    continue
                for a in range(len(idx)):
                    for c in range(a + 1, len(idx)):
                        i, j = idx[a], idx[c]
                        if (i, j) in seen:
                            continue
                        seen.add((i, j))
                        d = hashes[i] - hashes[j]
                        if d <= hamming and df.at[i, "md5"] != df.at[j, "md5"]:
                            uf.union(i, j); pairs.append((i, j, d, "near"))
    df = df.assign(group=[uf.find(i) for i in range(n)])
    return df, pairs


def group_stratified_split(df, seed=42, val=0.15, test=0.15):
    """Split at GROUP level, stratified by class (group label = majority class)."""
    g = df.groupby("group")["cls"].agg(lambda s: s.mode()[0]).reset_index()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    trv, te = next(sss.split(g, g["cls"]))
    g_trv = g.iloc[trv]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr, va = next(sss2.split(g_trv, g_trv["cls"]))
    lab = {}
    for i in g_trv.iloc[tr]["group"]: lab[i] = "train"
    for i in g_trv.iloc[va]["group"]: lab[i] = "val"
    for i in g.iloc[te]["group"]: lab[i] = "test"
    return df.assign(split=df["group"].map(lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", default="D1")
    ap.add_argument("--hamming", type=int, default=3,
                    help="pHash distance for near-duplicates (0 = exact only, max 3 for full recall)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--existing", action="store_true")
    a = ap.parse_args()

    df = list_images(a.root, a.existing)
    print(f"[{a.name}] images found: {len(df)}  classes: {df['cls'].nunique()}")
    df, bad = hash_images(df)
    if bad:
        print(f"WARNING: {len(bad)} unreadable files (listed in duplicates CSV as corrupt)")
    df = df[df["md5"].notna()].reset_index(drop=True)

    df["cls"].value_counts().sort_index().rename_axis("class").reset_index(name="count") \
        .to_csv(f"counts_{a.name}.csv", index=False)

    df, pairs = find_groups(df, a.hamming)
    dup = pd.DataFrame([{"img_a": df.at[i, "path"], "img_b": df.at[j, "path"],
                         "cls_a": df.at[i, "cls"], "cls_b": df.at[j, "cls"],
                         "distance": d, "type": t} for i, j, d, t in pairs])
    for p, e in bad:
        dup = pd.concat([dup, pd.DataFrame([{"img_a": p, "type": "corrupt", "img_b": e}])])
    dup.to_csv(f"duplicates_{a.name}.csv", index=False)

    n_exact = sum(1 for p in pairs if p[3] == "exact")
    n_near = len(pairs) - n_exact
    cross_cls = sum(1 for i, j, _, _ in pairs if df.at[i, "cls"] != df.at[j, "cls"])
    print(f"exact-duplicate pairs: {n_exact} | near-duplicate pairs: {n_near} | "
          f"pairs with DIFFERENT labels (label noise!): {cross_cls}")

    if a.existing:
        leak = df.groupby("group")["split"].nunique()
        leak_groups = leak[leak > 1].index
        print(f"LEAKAGE: {len(leak_groups)} duplicate groups span more than one split "
              f"({df['group'].isin(leak_groups).sum()} images)")
        df.to_csv(f"split_{a.name}_existing_audit.csv", index=False)
    else:
        df = group_stratified_split(df, seed=a.seed)
        df[["path", "cls", "split", "group"]].to_csv(f"split_{a.name}.csv", index=False)
        t1 = pd.crosstab(df["cls"], df["split"])[["train", "val", "test"]]
        t1["total"] = t1.sum(axis=1)
        t1.loc["Total"] = t1.sum()
        t1.to_csv(f"table1_{a.name}.csv")
        print("\nTable 1 (leakage-safe split):\n", t1)


if __name__ == "__main__":
    main()
