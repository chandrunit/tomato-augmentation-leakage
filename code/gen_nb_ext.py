import base64, io, json, tarfile, hashlib
files = ["train_tomswinnet.py", "make_ext_split.py", "ext_aggregate.py"]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in files: t.add(f)
B = base64.b64encode(buf.getvalue()).decode(); MD5 = hashlib.md5(B.encode()).hexdigest()
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
HEAD = f'''# ===== Cell 1: setup (do not edit) =====
import base64, io, tarfile, os, hashlib
os.chdir('/kaggle/working')
B = "{B}"
print('scripts checksum', hashlib.md5(B.encode()).hexdigest(), '(expected {MD5})')
tarfile.open(fileobj=io.BytesIO(base64.b64decode(B)), mode='r:gz').extractall('.')
!pip install -q timm imagehash kagglehub
'''
DATA = {
 "npd": '''# NPD must be attached as an Input BEFORE "Save & Run All" (see the instructions above)
import glob
hits = sorted([d for d in glob.glob('/kaggle/input/**/train', recursive=True)
               if os.path.isdir(d) and os.path.isdir(os.path.join(os.path.dirname(d), 'valid'))
               and any(x.lower().startswith('tomato') for x in os.listdir(d))], key=len)
if hits:
    root = os.path.dirname(hits[0])
else:
    root = None
    try:
        import kagglehub
        root = kagglehub.dataset_download('vipoooool/new-plant-diseases-dataset')
    except Exception as e:
        print('kagglehub:', str(e)[:200])
    if root is None:
        print('Contents of /kaggle/input:')
        for d, s_, f_ in os.walk('/kaggle/input', followlinks=True):
            if d.count(os.sep) <= 5: print('  ', d)
        msg = ('DATASET NOT ATTACHED. In the editor: right panel -> + Add Input -> search '
               '"New Plant Diseases Dataset" (by vipoooool) -> click + to add. Then Save & Run All again.')
        print(msg)
        raise RuntimeError(msg)
print('dataset at', root)
!python make_ext_split.py npd "{root}" npd_splits.csv
!nvidia-smi --query-gpu=name,memory.total --format=csv
''',
 "tv": '''!git clone -q --filter=blob:none --sparse https://github.com/mamta-joshi-gehlot/Tomato-Village.git
!cd Tomato-Village && git sparse-checkout set "Variant-a(Multiclass Classification)" && git checkout -q dfc2460 && git log -1 --format='commit %h'
!python make_ext_split.py tv "Tomato-Village/Variant-a(Multiclass Classification)" tv_splits.csv
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''}
RUN = '''# ===== Cell 2: training, official (leaky) split and clean group split, both GPUs in parallel =====
import subprocess, os
os.chdir('/kaggle/working')
CSV, SEEDS, EXTRA = "{csv}", "{seeds}", "{extra}"
def run(model, col):
    return (f'python train_tomswinnet.py --data_root . --csv {{CSV}} --split_col {{col}} --model {{model}} '
            f'--workers 2 --out results --seeds {{SEEDS}} --allow_leakage --delete_ckpt {{EXTRA}} >> log_{{model}}_{{col}}.txt 2>&1')
def launch(j0, j1):
    p0 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=0; ' + ' ; '.join(j0), shell=True)
    p1 = subprocess.Popen('export CUDA_VISIBLE_DEVICES=1; ' + ' ; '.join(j1), shell=True)
    p0.wait(); p1.wait()
launch([run('{m0}', 'off'), run('{m0}', 'grp')], [run('{m1}', 'off'), run('{m1}', 'grp')])
'''
FIN = '''# ===== Cell 3: results =====
!rm -rf results/*.pt Tomato-Village
!grep -h -E '===|Wilson|Error|Traceback' log_*.txt
!python ext_aggregate.py results {csv} {name}
!zip -q -r {z} results log_*.txt {csv}; ls -lh {z}
print('DONE. Download {z} from the Output tab and send it to Chandru.')
'''
JOBS = {
 "N1": ("npd", "New Plant Diseases (tomato, 10 classes)", "cnn", "swin", "ResNet152 and Swin-T", "42", "--epochs 15 --patience 4", "about 2-3"),
 "N2": ("npd", "New Plant Diseases (tomato, 10 classes)", "convnext", "tomswinnet", "ConvNeXt-T and TomSwinNet", "42", "--epochs 15 --patience 4", "about 3-4"),
 "V1": ("tv", "Tomato-Village (Variant-a, 8 classes)", "cnn", "swin", "ResNet152 and Swin-T", "42 43 44", "", "about 2-3"),
 "V2": ("tv", "Tomato-Village (Variant-a, 8 classes)", "convnext", "tomswinnet", "ConvNeXt-T and TomSwinNet", "42 43 44", "", "about 3-5"),
}
for j, (ds, dname, m0, m1, mt, seeds, extra, hrs) in JOBS.items():
    csv = f"{ds}_splits.csv"; z = f"results_{j}.zip"
    step0 = ("0. **FIRST attach the dataset:** right panel → **+ Add Input** → search **New Plant Diseases Dataset** (by *vipoooool*) → click **+**. Without this, the run fails.\n" if ds == "npd" else "")
    tam0 = ("முதலில் **+ Add Input** → *New Plant Diseases Dataset (vipoooool)* → **+** கொடுக்கவும். பிறகு " if ds == "npd" else "")
    intro = f"""# Paper A (data leakage) - job {j}: {dname}
**{mt}**, each trained twice:
- `off`: the dataset's **official split**. Our audit found it leaks: copies of the same photo are in train and test.
- `grp`: a **clean group-aware split** with the same proportions. No photo appears in two splits.

Seeds: {seeds}. Estimated time: {hrs} hours on GPU T4 x2 (estimate).

**How to run (do not change any code):**
{step0}1. Right panel → **Session options**: Accelerator = **GPU T4 x2**, Internet = **On** (phone-verified account).
2. **Save Version** → **Save & Run All (Commit)** → **Save**. You can close the browser.
3. When it shows **Complete** → open it → **Output** → download **{z}** → send to Chandru.

If it fails, send Chandru a screenshot of the **Logs** tab.

**தமிழில்:** {tam0}GPU T4 x2 மற்றும் Internet On → Save Version → Save & Run All (Commit). Complete ஆனதும் Output-ல் **{z}**-ஐ download செய்து Chandru-க்கு அனுப்புங்கள். Code-ஐ மாற்ற வேண்டாம்.
"""
    nb = {"cells": [md(intro), code(HEAD + DATA[ds]),
                    code(RUN.format(csv=csv, seeds=seeds, extra=extra, m0=m0, m1=m1)),
                    code(FIN.format(csv=csv, name=f"{ds.upper()}_{j}", z=z))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(f"paperA_ext/PaperA_{j}.ipynb", "w"), indent=1)
print("scripts md5", MD5)
