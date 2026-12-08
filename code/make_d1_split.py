"""Dataset I (PlantVillage tomato): duplicate audit + group IDs for leakage-safe splitting.
Exact duplicates (MD5) and near-duplicates (pHash Hamming <= 3) are put in the same group,
so they always fall in the same train/val/test subset.
Usage: python make_d1_split.py <root_with_Tomato___folders> <out.csv> [--prefix PATH_PREFIX]
Output columns: path (prefix + relative path), cls, original_id (group id), aug ('original')
"""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import imagehash
import pandas as pd
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def h(p):
    with open(p, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with Image.open(p) as im:
        ph = int(str(imagehash.phash(im.convert("RGB"))), 16)
    return md5, ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--hamming", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = []
    for cls in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, cls)
        if os.path.isdir(d) and cls.startswith("Tomato"):
            for f in sorted(os.listdir(d)):
                if os.path.splitext(f)[1].lower() in EXTS:
                    rows.append((os.path.join(d, f), cls, os.path.join(a.prefix, cls, f) if a.prefix else os.path.join(cls, f)))
    with Pool(a.workers) as pool:
        hs = pool.map(h, [r[0] for r in rows], chunksize=64)
    n = len(rows); par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            par[max(ri, rj)] = min(ri, rj)

    exact = near = 0; pairs = []
    by_md5 = defaultdict(list)
    for i, (m, _) in enumerate(hs):
        by_md5[m].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            union(idx[0], j); exact += 1; pairs.append((idx[0], j))
    seen = set()
    for q in range(4):  # pigeonhole: distance <= 3 => one 16-bit quarter identical
        b = defaultdict(list)
        for i, (_, ph) in enumerate(hs):
            b[(ph >> (16 * q)) & 0xFFFF].append(i)
        for idx in b.values():
            if len(idx) > 2000:
                continue
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    i, j = idx[x], idx[y]
                    if (i, j) in seen or hs[i][0] == hs[j][0]:
                        continue
                    seen.add((i, j))
                    if bin(hs[i][1] ^ hs[j][1]).count("1") <= a.hamming:
                        union(i, j); near += 1; pairs.append((i, j))
    cross = sum(1 for i, j in pairs if rows[i][1] != rows[j][1])
    df = pd.DataFrame(dict(path=[r[2] for r in rows], cls=[r[1] for r in rows],
                           original_id=[f"g{find(i):05d}" for i in range(n)], aug="original"))
    df.to_csv(a.out, index=False)
    sizes = df.original_id.value_counts()
    audit = dict(images=n, classes=int(df.cls.nunique()), exact_duplicate_pairs=exact,
                 near_duplicate_pairs=near, pairs_with_different_labels=cross,
                 groups=int(len(sizes)), images_in_multi_image_groups=int(sizes[sizes > 1].sum()),
                 largest_group=int(sizes.max()))
    print(json.dumps(audit, indent=1))
    json.dump(audit, open(os.path.splitext(a.out)[0] + "_audit.json", "w"), indent=1)
    print(df.cls.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
