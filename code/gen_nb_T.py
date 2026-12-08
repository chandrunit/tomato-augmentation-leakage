"""Paper A: Taiwan extra seeds (43, 44) for the core models ResNet152, Swin-T, ConvNeXt-T, TomSwinNet (concat).
Each notebook = one seed: leaky 5-fold (leak0..4) + clean photo-grouped 5-fold (cv0..4) per model = 40 runs.
Same recipe and same fixed splits (random_state 42) as the seed-42 runs; only the training seed changes.
Usage (in PaperA_code): python gen_nb_T.py <outdir>
"""
import base64, io, json, os, sys, tarfile, hashlib
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
files = ["train_tomswinnet.py", "make_split.py", "make_leaky_split.py", "make_cv_split.py", "cv_aggregate.py"]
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
!python make_cv_split.py taiwan_leaky.csv taiwan_all.csv
!rm -f taiwan.7z
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''
RUN = '''# ===== Cell 2: training, leaky + clean, both GPUs in parallel =====
import subprocess, os
os.chdir('/kaggle/working')
SEED = {seed}
def run(model, col, leaky):
    flag = '--allow_leakage' if leaky else ''
    return (f'python train_tomswinnet.py --data_root . --csv taiwan_all.csv --split_col {{col}} --model {{model}} '
            f'--workers 2 --out results --seeds {{SEED}} {{flag}} --delete_ckpt >> log_{{model}}_{{col}}.txt 2>&1')
def jobs(model):
    return [run(model, f'leak{{k}}', True) for k in range(5)] + [run(model, f'cv{{k}}', False) for k in range(5)]
p0 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=0; ' + ' ; '.join(jobs('tomswinnet') + jobs('swin')), shell=True)
p1 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=1; ' + ' ; '.join(jobs('cnn') + jobs('convnext')), shell=True)
p0.wait(); p1.wait()
print('training finished')
'''
FIN = '''# ===== Cell 3: results =====
!rm -rf results/*.pt taiwan
!grep -h -E '===|Error|Traceback' log_*.txt | head -80
!python cv_aggregate.py results --prefix leak --ref tomswinnet --out results/leak_summary_seed{seed}.json
!python cv_aggregate.py results --prefix cv --ref tomswinnet --out results/cv_summary_seed{seed}.json
!zip -q -r {z} results log_*.txt taiwan_all.csv; ls -lh {z}
print('DONE. Download {z} from the Output tab and send it to Chandru.')
'''
for seed in (43, 44):
    j = f"T{seed}"; z = f"results_{j}.zip"
    intro = f"""# Paper A - job {j}: Taiwan, seed {seed}
**ResNet152, Swin-T, ConvNeXt-T and TomSwinNet** (the core models used on all three datasets), leaky 5-fold and clean 5-fold, training seed **{seed}**.
This repeats the seed-42 runs with a new random seed, so we can report mean ± SD across 3 seeds.

Estimated time: about 6-8 hours on GPU T4 x2 (estimate; under the 12-hour limit).

**How to run (do not change any code):**
1. Right panel → **Session options**: Accelerator = **GPU T4 x2**, Internet = **On** (phone-verified account).
2. **Save Version** → **Save & Run All (Commit)** → **Save**. You can close the browser.
3. When it shows **Complete** → open it → **Output** → download **{z}** → send to Chandru.
If it fails, send Chandru a screenshot of the **Logs** tab.
"""
    nb = {"cells": [md(intro), code(SETUP), code(RUN.format(seed=seed)), code(FIN.format(seed=seed, z=z))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(out, f"PaperA_{j}.ipynb"), "w"), indent=1)
print("scripts md5", MD5)
