import base64, io, json, tarfile, hashlib
files = ["train_tomswinnet.py", "make_split.py", "make_leaky_split.py", "cv_aggregate.py"]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in files: t.add(f)
B = base64.b64encode(buf.getvalue()).decode(); MD5 = hashlib.md5(B.encode()).hexdigest()
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
SETUP = f'''# ===== Cell 1: setup (do not edit) =====
import base64, io, tarfile, os, hashlib
os.chdir('/kaggle/working')
B = "{B}"
print('scripts checksum', hashlib.md5(B.encode()).hexdigest(), '(expected {MD5})')
tarfile.open(fileobj=io.BytesIO(base64.b64decode(B)), mode='r:gz').extractall('.')
!pip install -q timm py7zr
!wget -q -O taiwan.7z "https://data.mendeley.com/public-files/datasets/ngdgg79rzb/files/255e82b6-2b3a-41d2-bd07-7bfaf284a533/file_downloaded"
!sha256sum taiwan.7z   # expected f623d13a7f0388dada08ca5b5f22716557defce3832f50ff6af7153e0eab676d
import py7zr; py7zr.SevenZipFile('taiwan.7z').extractall('.')
!python make_split.py taiwan.7z taiwan_group_split.csv
!python make_leaky_split.py taiwan_group_split.csv taiwan_leaky.csv
!rm -f taiwan.7z
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''
RUN = '''# ===== Cell 2: training on LEAKY splits (both GPUs in parallel) =====
import subprocess, os
os.chdir('/kaggle/working')
def run(model, col, extra=''):
    return (f'python train_tomswinnet.py --data_root . --csv taiwan_leaky.csv --split_col {col} --model {model} '
            f'--workers 2 --out results --seeds 42 --allow_leakage --delete_ckpt {extra} >> log_{model}_{col}.txt 2>&1')
def jobs(model, extra=''):
    return [run(model, f'leak{k}', extra) for k in range(5)] + [run(model, 'pub', extra)]
def launch(j0, j1):
    p0 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=0; ' + ' ; '.join(j0), shell=True)
    p1 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=1; ' + ' ; '.join(j1), shell=True)
    p0.wait(); p1.wait()
'''
FIN = '''# ===== Cell 3: results =====
!rm -rf results/*.pt taiwan
!grep -h -E '===|Wilson|Error' log_*.txt
!python cv_aggregate.py results --prefix leak --ref {ref}
!grep -h -A3 'SUMMARY' log_*_pub.txt
!zip -q -r {z} results log_*.txt *.csv; ls -lh {z}
print('DONE. Download {z} from the Output tab and send it to Chandru.')
'''
EFF = "--epochs 80 --patience 12"
JOBS = {
 "L1": ("TomSwinNet (concat) and TomSwinNet-gated", "jobs('tomswinnet')", "jobs('tsn_gated')", "tomswinnet", "3"),
 "L2": ("TomSwinNet-attention, TomSwinNet-sequential and Swin-T", "jobs('tsn_attn')", "jobs('sequential') + jobs('swin')", "tsn_attn", "3"),
 "L3": ("ResNet152, ConvNeXt-T, MaxViT-T and EfficientNet-B4", "jobs('cnn') + jobs('convnext')", f"jobs('maxvit') + jobs('effnet', '{EFF}')", "cnn", "3-4"),
}
for j, (title, g0, g1, ref, hrs) in JOBS.items():
    intro = f"""# Paper A (data leakage) - job {j}
**Leaky-split training: {title}** on Dataset II (Taiwan tomato leaves).
These runs deliberately reproduce the common *leaky* evaluation (copies of the same photo in train and test), so we can measure how much leakage inflates accuracy compared with our clean results.

Estimated time: about {hrs} hours on GPU T4 x2 (estimate).

**How to run (do not change any code):**
1. Right panel → **Session options**: Accelerator = **GPU T4 x2**, Internet = **On** (phone-verified account).
2. **Save Version** → **Save & Run All (Commit)** → **Save**. You can close the browser.
3. When it shows **Complete** → open it → **Output** → download **results_{j}.zip** → send to Chandru.
If it fails, send Chandru a screenshot of the **Logs** tab.
"""
    nb = {"cells": [md(intro), code(SETUP), code(RUN + f"launch({g0}, {g1})\n"), code(FIN.format(ref=ref, z=f"results_{j}.zip"))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(f"paperA_jobs/PaperA_{j}.ipynb", "w"), indent=1)
print("scripts md5", MD5)
