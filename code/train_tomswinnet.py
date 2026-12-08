"""
TomSwinNet - leakage-free retraining on Dataset II (Taiwan tomato leaves)
=========================================================================
Uses taiwan_group_split.csv (split by ORIGINAL photo, no copies across splits).

Models (--model):
  tomswinnet  : ResNet152 branch + Swin-T branch in parallel, features concatenated -> MLP head
  sequential  : ResNet152 stage-3 feature maps -> Swin-style transformer blocks -> head
  cnn         : ResNet152 only   (baseline / ablation)
  swin        : Swin-T only      (baseline / ablation)
  effnet      : EfficientNet-B4  (baseline)

Reports on the TEST set (94 original photos):
  accuracy, macro precision/recall/F1, macro specificity, Cohen's kappa, MCC,
  macro one-vs-rest AUC, G-mean  -- each with a bootstrap 95% CI (2000 resamples),
  plus Wilson 95% CI for accuracy, per-class report and confusion matrix.
Run several seeds (--seeds 42 43 44) to also report mean +/- SD across runs.

Kaggle usage
------------
  !pip install -q timm
  !python train_tomswinnet.py --data_root /kaggle/input/<your-dataset> \
        --csv /kaggle/input/<your-dataset>/taiwan_group_split.csv \
        --model tomswinnet --seeds 42 43 44 --out /kaggle/working/results
  (data_root = the folder that CONTAINS the 'taiwan' folder)
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import timm


# ----------------------------------------------------------------------------- data
class LeafDS(Dataset):
    def __init__(self, df, root, classes, tf):
        self.p = [os.path.join(root, x) for x in df["path"]]
        self.y = [classes.index(c) for c in df["cls"]]
        self.tf = tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            return self.tf(im.convert("RGB")), self.y[i]


def make_loaders(a, df, classes):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(a.img, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    eval_tf = transforms.Compose([
        transforms.Resize((a.img, a.img)), transforms.ToTensor(), transforms.Normalize(mean, std)])

    sp = df[a.split_col]
    tr = df[sp == "train"]
    if a.no_publisher_aug:  # use only original photos for training (Option B)
        tr = tr[tr.aug == "original"]
    if a.allow_leakage:  # Paper A: reproduce leaky practice (all images, copies allowed across splits)
        va, te = df[sp == "val"], df[sp == "test"]
    else:
        va = df[(sp == "val") & (df.aug == "original")]   # originals only
        te = df[(sp == "test") & (df.aug == "original")]  # originals only
        # safety check: no original photo in two splits
        s = {k: set(v.original_id) for k, v in [("tr", tr), ("va", va), ("te", te)]}
        assert not (s["tr"] & s["va"] or s["tr"] & s["te"] or s["va"] & s["te"]), "LEAKAGE in split!"

    kw = dict(batch_size=a.bs, num_workers=a.workers, pin_memory=True)
    return (DataLoader(LeafDS(tr, a.data_root, classes, train_tf), shuffle=True, drop_last=True, **kw),
            DataLoader(LeafDS(va, a.data_root, classes, eval_tf), shuffle=False, **kw),
            DataLoader(LeafDS(te, a.data_root, classes, eval_tf), shuffle=False, **kw),
            len(tr), len(va), len(te), list(te.original_id), list(te.path))


# ----------------------------------------------------------------------------- models
class Head(nn.Module):
    def __init__(self, d, n, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 512),
                                 nn.GELU(), nn.Dropout(drop), nn.Linear(512, n))

    def forward(self, x):
        return self.net(x)


class TomSwinNetParallel(nn.Module):
    """CNN (local lesion texture) || Swin (global context) -> concat fusion -> head."""
    def __init__(self, n, pretrained=True, cnn="resnet152", swin="swin_tiny_patch4_window7_224"):
        super().__init__()
        self.cnn = timm.create_model(cnn, pretrained=pretrained, num_classes=0)
        self.swin = timm.create_model(swin, pretrained=pretrained, num_classes=0)
        self.head = Head(self.cnn.num_features + self.swin.num_features, n)

    def forward(self, x):
        return self.head(torch.cat([self.cnn(x), self.swin(x)], dim=1))


class TomSwinNetSequential(nn.Module):
    """ResNet stage-3 feature maps (14x14 tokens) -> windowed transformer blocks -> head."""
    def __init__(self, n, pretrained=True, cnn="resnet152", depth=4, dim=384, heads=6):
        super().__init__()
        self.cnn = timm.create_model(cnn, pretrained=pretrained, features_only=True, out_indices=(3,))
        c = self.cnn.feature_info.channels()[-1]
        self.proj = nn.Conv2d(c, dim, 1)
        self.pos = nn.Parameter(torch.zeros(1, 14 * 14, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, 0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, depth)
        self.head = Head(dim, n)

    def forward(self, x):
        f = self.proj(self.cnn(x)[-1])                      # B, dim, 14, 14
        t = f.flatten(2).transpose(1, 2)
        t = t + self.pos[:, : t.shape[1]]
        return self.head(self.tr(t).mean(1))


class TomSwinNetFusion(nn.Module):
    """Ablation: CNN || Swin with a learned fusion instead of plain concatenation.
    mode='gated': g = sigmoid(W[c;s]); f = g*Pc(c) + (1-g)*Ps(s)
    mode='attn' : [CLS, Pc(c), Ps(s)] -> 2 transformer layers -> CLS"""
    def __init__(self, n, pretrained=True, mode="gated", d=512):
        super().__init__()
        self.mode = mode
        self.cnn = timm.create_model("resnet152", pretrained=pretrained, num_classes=0)
        self.swin = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0)
        c, w = self.cnn.num_features, self.swin.num_features
        self.pc, self.ps = nn.Linear(c, d), nn.Linear(w, d)
        if mode == "gated":
            self.gate = nn.Sequential(nn.Linear(c + w, d), nn.Sigmoid())
        else:
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.typ = nn.Parameter(torch.zeros(1, 3, d))
            layer = nn.TransformerEncoderLayer(d, 8, d * 4, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.tr = nn.TransformerEncoder(layer, 2)
        self.head = Head(d, n)

    def forward(self, x):
        c, s = self.cnn(x), self.swin(x)
        if self.mode == "gated":
            g = self.gate(torch.cat([c, s], 1))
            f = g * self.pc(c) + (1 - g) * self.ps(s)
        else:
            t = torch.stack([self.pc(c), self.ps(s)], 1)
            t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.typ
            f = self.tr(t)[:, 0]
        return self.head(f)


MODEL_CHOICES = ["tomswinnet", "sequential", "tsn_gated", "tsn_attn", "cnn", "swin", "effnet", "convnext", "maxvit"]


def build(name, n, pretrained):
    if name in ("tsn_gated", "tsn_attn"):
        return TomSwinNetFusion(n, pretrained, mode=name.split("_")[1])
    if name == "tomswinnet":
        return TomSwinNetParallel(n, pretrained)
    if name == "sequential":
        return TomSwinNetSequential(n, pretrained)
    timm_name = {"cnn": "resnet152", "swin": "swin_tiny_patch4_window7_224",
                 "effnet": "efficientnet_b4", "convnext": "convnext_tiny",
                 "maxvit": "maxvit_tiny_tf_224"}[name]
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=n)


# ----------------------------------------------------------------------------- metrics
def metrics(y, p, prob, k):
    cm = confusion_matrix(y, p, labels=list(range(k)))
    tp = np.diag(cm); fn = cm.sum(1) - tp; fp = cm.sum(0) - tp; tn = cm.sum() - tp - fn - fp
    sens = np.divide(tp, tp + fn, out=np.zeros(k), where=(tp + fn) > 0)
    spec = np.divide(tn, tn + fp, out=np.zeros(k), where=(tn + fp) > 0)
    try:
        auc = roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(k)))
    except ValueError:
        auc = float("nan")
    return dict(accuracy=accuracy_score(y, p),
                precision=precision_score(y, p, average="macro", zero_division=0),
                recall=recall_score(y, p, average="macro", zero_division=0),
                f1=f1_score(y, p, average="macro", zero_division=0),
                specificity=spec.mean(),
                kappa=cohen_kappa_score(y, p),
                mcc=matthews_corrcoef(y, p),
                auc=auc,
                gmean=float(np.prod(sens) ** (1 / k)))


def bootstrap_ci(y, p, prob, k, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(metrics(y, p, prob, k).keys())
    vals = {m: [] for m in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < k:
            continue
        for m, v in metrics(y[i], p[i], prob[i], k).items():
            vals[m].append(v)
    return {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in vals.items()}


def wilson(correct, n, z=1.96):
    ph = correct / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


# ----------------------------------------------------------------------------- train
@torch.no_grad()
def predict(model, dl, dev):
    model.eval(); ys, ps, loss_sum, n = [], [], 0.0, 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out = model(x)
        loss_sum += nn.functional.cross_entropy(out.float(), y, reduction="sum").item(); n += len(y)
        ps.append(out.float().softmax(1).cpu()); ys.append(y.cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), loss_sum / n


def run(a, seed, df, classes, dev):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va, te, ntr, nva, nte, te_ids, te_paths = make_loaders(a, df, classes)
    print(f"\n=== {a.model} | {a.split_col} | seed {seed} | train {ntr} imgs | val {nva} | test {nte} ===")
    model = build(a.model, len(classes), not a.no_pretrained).to(dev)
    if a.freeze:  # fast CPU mode: keep pretrained backbones frozen, train only the head
        for n_, p_ in model.named_parameters():
            p_.requires_grad = not (n_.startswith("cnn.") or n_.startswith("swin.")) and any(
                k in n_ for k in ("head", "classifier", "fc.", "proj", "pos", "tr.", "pc.", "ps.", "gate", "cls", "typ"))
        print("trainable params:", sum(p_.numel() for p_ in model.parameters() if p_.requires_grad))
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr if not a.freeze else 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, wait, hist = 1e9, 0, []
    tag = f"{a.model}_seed{seed}" if a.split_col == "split" else f"{a.model}_{a.split_col}_seed{seed}"
    ckpt = os.path.join(a.out, f"{tag}.pt")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl, tc, tn = 0.0, 0, 0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                out = model(x); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
        sched.step()
        vy, vp, vl = predict(model, va, dev)
        va_acc = (vp.argmax(1) == vy).mean()
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, train_acc=tc / tn, val_loss=vl, val_acc=float(va_acc)))
        print(f"ep {ep+1:02d} | train loss {tl/tn:.4f} acc {tc/tn:.4f} | val loss {vl:.4f} acc {va_acc:.4f} | {time.time()-t0:.0f}s")
        if vl < best - 1e-4:
            best, wait = vl, 0; torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= a.patience:
                print(f"early stopping at epoch {ep+1}"); break
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    ty, tp_, _ = predict(model, te, dev)
    pred = tp_.argmax(1); k = len(classes)
    res = dict(seed=seed, model=a.model, split_col=a.split_col, frozen_backbone=a.freeze, n_train=ntr, n_val=nva, n_test=nte,
               test=metrics(ty, pred, tp_, k),
               ci95_bootstrap=bootstrap_ci(ty, pred, tp_, k),
               accuracy_ci95_wilson=wilson(int((pred == ty).sum()), len(ty)),
               confusion_matrix=confusion_matrix(ty, pred).tolist(),
               per_class=classification_report(ty, pred, target_names=classes, output_dict=True, zero_division=0),
               history=hist)
    np.savez(os.path.join(a.out, f"{tag}_test_preds.npz"), y=ty, prob=tp_, classes=classes, ids=np.array(te_ids), paths=np.array(te_paths))
    if a.delete_ckpt:
        os.remove(ckpt)
    print("TEST:", {m: round(v, 4) for m, v in res["test"].items()})
    print("Accuracy 95% CI (Wilson):", [round(x, 4) for x in res["accuracy_ci95_wilson"]])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder that contains the 'taiwan' folder")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default="tomswinnet", choices=MODEL_CHOICES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--no_publisher_aug", action="store_true",
                    help="train on original photos only (on-the-fly augmentation still applied)")
    ap.add_argument("--split_col", default="split", help="CSV column with train/val/test labels (e.g. cv0..cv4)")
    ap.add_argument("--allow_leakage", action="store_true",
                    help="Paper A only: evaluate on all images of the split, copies allowed across splits")
    ap.add_argument("--delete_ckpt", action="store_true", help="delete the checkpoint after testing")
    ap.add_argument("--freeze", action="store_true", help="fast CPU mode: train only the classifier head")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--max_train", type=int, default=0, help="debug: limit train images")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.threads:
        torch.set_num_threads(a.threads)
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    df = pd.read_csv(a.csv)
    classes = sorted(df.cls.unique())
    if a.max_train:
        keep = df[df[a.split_col] == "train"].groupby("cls", group_keys=False).apply(
            lambda g: g.head(max(1, a.max_train // len(classes))))
        df = pd.concat([keep, df[df[a.split_col] != "train"]])

    runs = [run(a, s, df, classes, dev) for s in a.seeds]
    summary = {m: dict(mean=float(np.mean([r["test"][m] for r in runs])),
                       sd=float(np.std([r["test"][m] for r in runs], ddof=1)) if len(runs) > 1 else 0.0)
               for m in runs[0]["test"]}
    out = dict(model=a.model, classes=classes, seeds=a.seeds, summary_mean_sd=summary, runs=runs,
               config=vars(a))
    path = os.path.join(a.out, f"{a.model}_results.json" if a.split_col == "split" else f"{a.model}_{a.split_col}_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n===== SUMMARY over seeds", a.seeds, "=====")
    for m, v in summary.items():
        print(f"{m:12s} {v['mean']:.4f} +/- {v['sd']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
