"""Paper A: leaky (official) vs clean (group-aware) splits for New Plant Diseases (tomato) and Tomato-Village.

Usage:
  python make_ext_split.py npd <dataset_root> npd_splits.csv
  python make_ext_split.py tv  <repo_root>    tv_splits.csv

Steps
1. List tomato images in the official folders.
2. Group copies of the same original photo:
   - exact duplicates (MD5)
   - near-duplicates (pHash, minimum over the 8 rotations/flips, Hamming <= 3)
   - Tomato-Village only: file names IMG..._N (augmented copies of IMG...)
   Same method as our audit (PaperA_dataset_audit.md).
3. Write two split columns:
   off : the OFFICIAL split (leaky).
         NPD: official train -> 90% train / 10% val (image-level, as users do), official valid -> test.
         TV : official train / val / test folders.
   grp : CLEAN group-aware split with the same proportions as 'off'. Stratified by class.
         No group (original photo) appears in two splits.
The CSV has columns path (relative to the current folder), cls, official, original_id (= group id), off, grp.
"""
import hashlib
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import imagehash
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_split_root(root, need, cls_filter=None):
    """First folder (shortest path) that contains all subfolders in `need`, each with class folders."""
    cands = []
    for d, subs, _ in os.walk(root, followlinks=True):
        if all(n in subs for n in need):
            ok = True
            for n in need:
                cl = [c for c in os.listdir(os.path.join(d, n)) if os.path.isdir(os.path.join(d, n, c))]
                if cls_filter:
                    cl = [c for c in cl if cls_filter(c)]
                ok &= len(cl) > 0
            if ok:
                cands.append(d)
    assert cands, f"no folder with {need} under {root}"
    return sorted(cands, key=len)[0]


def list_images(base, splits, cls_filter=None):
    rows = []
    for sp in splits:
        for c in sorted(os.listdir(os.path.join(base, sp))):
            cd = os.path.join(base, sp, c)
            if not os.path.isdir(cd) or (cls_filter and not cls_filter(c)):
                continue
            for f in sorted(os.listdir(cd)):
                if os.path.splitext(f)[1].lower() in EXTS:
                    rows.append(dict(path=os.path.relpath(os.path.join(cd, f)), cls=c, official=sp))
    return pd.DataFrame(rows)


def _hash(p):
    try:
        with open(p, "rb") as fh:
            m = hashlib.md5(fh.read()).hexdigest()
        with Image.open(p) as im:
            im = im.convert("RGB")
            v = [im, im.transpose(Image.FLIP_LEFT_RIGHT)]
            v = [x.rotate(a, expand=True) for x in v for a in (0, 90, 180, 270)]
            return m, str(min((imagehash.phash(x) for x in v), key=str))
    except Exception:
        return None, None


class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[b] = a


def group(df, ham=3, name_rule=False):
    with Pool(os.cpu_count()) as pool:
        hs = pool.map(_hash, df.path, chunksize=64)
    df["md5"], df["phash"] = [h[0] for h in hs], [h[1] for h in hs]
    bad = df.md5.isna().sum()
    if bad:
        print("unreadable images dropped:", bad)
        df = df[df.md5.notna()].reset_index(drop=True)
    uf = UF(len(df))
    for idx in df.groupby("md5").indices.values():
        for j in idx[1:]: uf.union(idx[0], j)
    bits = [int(h, 16) for h in df.phash]
    for q in range(4):
        b = defaultdict(list)
        for i, x in enumerate(bits): b[(x >> (16 * q)) & 0xFFFF].append(i)
        for idx in b.values():
            if len(idx) > 500: continue
            for a in range(len(idx)):
                for c in range(a + 1, len(idx)):
                    if bin(bits[idx[a]] ^ bits[idx[c]]).count("1") <= ham: uf.union(idx[a], idx[c])
    if name_rule:  # Tomato-Village: IMG20220323100125_3.jpg is a copy of IMG20220323100125.jpg
        key = defaultdict(list)
        for i, p in enumerate(df.path):
            s = os.path.splitext(os.path.basename(p))[0]
            key[(df.cls[i], re.sub(r"_\d+$", "", s))].append(i)
        for idx in key.values():
            for j in idx[1:]: uf.union(idx[0], j)
    df["original_id"] = [uf.find(i) for i in range(len(df))]
    return df


def group_split(df, test, val, seed=42):
    g = df.groupby("original_id")["cls"].agg(lambda s: s.mode()[0]).reset_index()
    trv, te = next(StratifiedShuffleSplit(1, test_size=test, random_state=seed).split(g, g.cls))
    gt = g.iloc[trv]
    tr, va = next(StratifiedShuffleSplit(1, test_size=val / (1 - test), random_state=seed).split(gt, gt.cls))
    lab = {**{i: "train" for i in gt.iloc[tr].original_id}, **{i: "val" for i in gt.iloc[va].original_id},
           **{i: "test" for i in g.iloc[te].original_id}}
    return df.original_id.map(lab)


def report(df, col):
    tr = set(df.original_id[df[col] == "train"])
    for sp in ("val", "test"):
        s = df[df[col] == sp]
        print(f"  {col}/{sp}: {len(s)} imgs, {s.original_id.isin(tr).mean():.1%} share their original photo with train")
    print(f"  {col}/train: {(df[col]=='train').sum()} imgs")


def main():
    ds, root, out = sys.argv[1:4]
    if ds == "npd":
        isT = lambda c: c.lower().startswith("tomato")
        base = find_split_root(root, ["train", "valid"], isT)
        df = list_images(base, ["train", "valid"], isT)
        df = group(df)
        off = pd.Series("test", index=df.index)
        tr = df[df.official == "train"]
        t, v = train_test_split(tr.index, test_size=0.10, stratify=tr.cls, random_state=42)
        off[t], off[v] = "train", "val"
        df["off"] = off
    else:
        base = find_split_root(root, ["train", "val", "test"])
        df = list_images(base, ["train", "val", "test"])
        df = group(df, name_rule=True)
        df["off"] = df.official
    print("dataset folder:", base)
    print(f"images {len(df)} | original photos (groups) {df.original_id.nunique()} | classes {df.cls.nunique()}")
    print(df.groupby(["cls", "off"]).size().unstack(fill_value=0))
    frac = df.off.value_counts(normalize=True)
    df["grp"] = group_split(df, test=frac["test"], val=frac["val"])
    for c in ("off", "grp"):
        report(df, c)
    lk = df[df.grp != "train"].original_id.isin(set(df.original_id[df.grp == "train"])).mean()
    assert lk == 0, "grp split leaks!"
    df.drop(columns=["md5", "phash"]).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
