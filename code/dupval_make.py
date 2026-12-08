"""Paper A: build a blind human-validation set for our duplicate grouping.

Usage:  python dupval_make.py <npd_root> <tv_root> [n_pos] [n_hard] [n_rand]
Output: dupval_pairs.html (open in any browser, label, export CSV)
        dupval_key.csv    (hidden ground truth of our method; do NOT give to raters)

For each dataset the script samples three kinds of pairs:
  pos  : two images our method put in the SAME group. Each pair is tagged with the rule that links it
         (md5, phash Hamming distance, or Tomato-Village file-name rule).
  hard : same class, DIFFERENT groups, pHash distance 4-10 (just above our threshold of 3).
         These are the pairs most likely to be duplicates we missed.
  rand : same class, different groups, random.
Raters see the pairs shuffled, with no labels.
precision = share of 'pos' pairs judged duplicates; miss rate = share of 'hard'/'rand' pairs judged duplicates.
"""
import base64
import io
import json
import os
import random
import re
import sys
from collections import defaultdict

import pandas as pd
from PIL import Image

from make_ext_split import find_split_root, group, list_images

random.seed(42)
N_POS, N_HARD, N_RAND = (int(x) for x in (sys.argv[3:6] + ["60", "60", "20"][len(sys.argv[3:6]):]))


def ham(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def stem(p):
    return re.sub(r"_\d+$", "", os.path.splitext(os.path.basename(p))[0])


def load(ds, root):
    if ds == "NPD":
        isT = lambda c: c.lower().startswith("tomato")
        base = find_split_root(root, ["train", "valid"], isT)
        df = list_images(base, ["train", "valid"], isT)
        return group(df)
    base = find_split_root(root, ["train", "val", "test"])
    return group(list_images(base, ["train", "val", "test"]), name_rule=True)


def sample(ds, df):
    out = []
    # positives: one pair per randomly chosen multi-image group
    gs = [g for g, idx in df.groupby("original_id").indices.items() if len(idx) > 1]
    random.shuffle(gs)
    for g in gs[:N_POS]:
        i, j = random.sample(list(df.index[df.original_id == g]), 2)
        a, b = df.loc[i], df.loc[j]
        h = ham(a.phash, b.phash)
        rule = "md5" if a.md5 == b.md5 else ("phash" if h <= 3 else
               ("filename" if ds == "TV" and stem(a.path) == stem(b.path) else "transitive"))
        out.append(dict(kind="pos", rule=rule, ham=h, a=a.path, b=b.path, cls=a.cls))
    # hard negatives: same class, different group, Hamming 4..10 (found via 16-bit LSH buckets)
    bits = [int(h, 16) for h in df.phash]
    cand = set()
    for q in range(4):
        bk = defaultdict(list)
        for i, x in enumerate(bits): bk[(x >> (16 * q)) & 0xFFFF].append(i)
        for idx in bk.values():
            if len(idx) > 300: idx = random.sample(idx, 300)
            for u in range(len(idx)):
                for v in range(u + 1, len(idx)):
                    i, j = idx[u], idx[v]
                    if df.cls[i] == df.cls[j] and df.original_id[i] != df.original_id[j]:
                        h = bin(bits[i] ^ bits[j]).count("1")
                        if 4 <= h <= 10: cand.add((min(i, j), max(i, j), h))
    cand = sorted(cand); random.shuffle(cand)
    for i, j, h in cand[:N_HARD]:
        out.append(dict(kind="hard", rule="-", ham=h, a=df.path[i], b=df.path[j], cls=df.cls[i]))
    # random negatives: same class, different group
    n = 0
    while n < N_RAND:
        i, j = random.sample(range(len(df)), 2)
        if df.cls[i] == df.cls[j] and df.original_id[i] != df.original_id[j]:
            out.append(dict(kind="rand", rule="-", ham=ham(df.phash[i], df.phash[j]), a=df.path[i],
                            b=df.path[j], cls=df.cls[i])); n += 1
    for o in out: o["dataset"] = ds
    print(f"{ds}: pos {sum(o['kind']=='pos' for o in out)} | hard {sum(o['kind']=='hard' for o in out)} "
          f"(candidates {len(cand)}) | rand {n}")
    return out


def thumb(p, s=300):
    im = Image.open(p).convert("RGB"); im.thumbnail((s, s))
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Paper A - duplicate check</title>
<style>
body{font-family:system-ui,Arial,sans-serif;max-width:900px;margin:20px auto;padding:0 12px;color:#222}
.imgs{display:flex;gap:16px;justify-content:center;margin:14px 0}.imgs img{width:300px;height:300px;object-fit:contain;background:#eee;border-radius:6px}
button{font-size:16px;padding:10px 14px;margin:4px;border-radius:6px;border:1px solid #888;cursor:pointer;background:#fafafa}
button.sel{background:#2d6cdf;color:#fff;border-color:#2d6cdf}.bar{height:8px;background:#ddd;border-radius:4px}.bar div{height:8px;background:#2d6cdf;border-radius:4px}
.help{background:#f4f6fb;padding:10px 14px;border-radius:6px;font-size:14px;line-height:1.5}
</style></head><body>
<h2>Paper A: are these two images the same original photo?</h2>
<div class="help"><b>Same photo (S)</b>: one image is a rotated / flipped / mirrored / brightened / darkened / cropped / resized copy of the other.<br>
<b>Same leaf, different shot (L)</b>: the same physical leaf, but photographed again (different angle, position or moment).<br>
<b>Different (D)</b>: different leaves. <b>Unsure (U)</b>: cannot tell.<br>
Keys: S / L / D / U, and ← → to move. Your answers are saved in this browser. When finished, press <b>Export CSV</b> and send the file to Chandru.<br>
தமிழில்: ஒரே photo-வின் copy என்றால் S, அதே இலையை மீண்டும் எடுத்த படம் என்றால் L, வேறு இலை என்றால் D, தெரியவில்லை என்றால் U.</div>
<p>Rater name: <input id="rater" placeholder="your name"> &nbsp; Pair <b id="pos"></b> / __N__ &nbsp; (answered <b id="done"></b>)</p>
<div class="bar"><div id="prog" style="width:0"></div></div>
<div class="imgs"><img id="A"><img id="B"></div>
<div style="text-align:center">
<button data-v="same_photo">S - Same photo</button><button data-v="same_leaf">L - Same leaf, different shot</button>
<button data-v="different">D - Different</button><button data-v="unsure">U - Unsure</button><br>
<button id="prev">← Prev</button><button id="next">Next →</button><button id="exp">Export CSV</button></div>
<script>
const P=__PAIRS__; const KEY='dupval_'+__TAG__; let ans={}, i=0;
try{ans=JSON.parse(localStorage.getItem(KEY)||'{}');document.getElementById('rater').value=localStorage.getItem(KEY+'_r')||''}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(ans));localStorage.setItem(KEY+'_r',document.getElementById('rater').value)}catch(e){}}
function show(){const p=P[i];A.src=p.a;B.src=p.b;document.getElementById('pos').textContent=i+1;
 const n=Object.keys(ans).length;document.getElementById('done').textContent=n;document.getElementById('prog').style.width=(100*n/P.length)+'%';
 document.querySelectorAll('button[data-v]').forEach(b=>b.classList.toggle('sel',ans[p.id]===b.dataset.v));}
function pick(v){ans[P[i].id]=v;save();if(i<P.length-1)i++;show();}
document.querySelectorAll('button[data-v]').forEach(b=>b.onclick=()=>pick(b.dataset.v));
document.getElementById('prev').onclick=()=>{if(i>0)i--;show()};document.getElementById('next').onclick=()=>{if(i<P.length-1)i++;show()};
document.getElementById('rater').oninput=save;
document.onkeydown=e=>{if(e.target.tagName==='INPUT')return;const k=e.key.toLowerCase();
 if(k==='s')pick('same_photo');if(k==='l')pick('same_leaf');if(k==='d')pick('different');if(k==='u')pick('unsure');
 if(e.key==='ArrowLeft'&&i>0){i--;show()}if(e.key==='ArrowRight'&&i<P.length-1){i++;show()}};
document.getElementById('exp').onclick=()=>{const r=document.getElementById('rater').value||'anon';
 let csv='pair_id,rater,answer\\n'+P.map(p=>p.id+','+r.replace(/,/g,' ')+','+(ans[p.id]||'')).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='dupval_answers_'+r.replace(/\\W+/g,'_')+'.csv';a.click();};
show();
</script></body></html>"""


def main():
    npd_root, tv_root = sys.argv[1:3]
    pairs = []
    for ds, root in (("NPD", npd_root), ("TV", tv_root)):
        pairs += sample(ds, load(ds, root))
    random.shuffle(pairs)
    for k, p in enumerate(pairs): p["pair_id"] = f"P{k+1:03d}"
    key = pd.DataFrame(pairs)[["pair_id", "dataset", "kind", "rule", "ham", "cls", "a", "b"]]
    key.to_csv("dupval_key.csv", index=False)
    js = [dict(id=p["pair_id"], a=thumb(p["a"]), b=thumb(p["b"])) for p in pairs]
    html = HTML.replace("__PAIRS__", json.dumps(js)).replace("__N__", str(len(js))).replace("__TAG__", json.dumps("v1"))
    open("dupval_pairs.html", "w").write(html)
    print(f"saved dupval_pairs.html ({os.path.getsize('dupval_pairs.html')/1e6:.1f} MB, {len(js)} pairs) and dupval_key.csv")
    print(key.groupby(["dataset", "kind", "rule"]).size())


if __name__ == "__main__":
    main()
