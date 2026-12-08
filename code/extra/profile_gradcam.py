"""Efficiency profile (params, GFLOPs, latency, throughput) for all models, and
Grad-CAM figures for trained TomSwinNet / Swin-T / ResNet152 checkpoints on Dataset II fold-0 test photos.
Usage:
  python profile_gradcam.py profile --out results
  python profile_gradcam.py gradcam --csv taiwan_cv5.csv --data_root . --ckpt_dir results --out results
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode
from torchvision import transforms

from train_tomswinnet import MODEL_CHOICES, build

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def profile(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for m in MODEL_CHOICES:
        net = build(m, 6, pretrained=False).eval()
        params = sum(p.numel() for p in net.parameters()) / 1e6
        x = torch.randn(1, 3, 224, 224)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            net(x)
        gflops = fc.get_total_flops() / 2e9  # MACs-style GFLOPs (FLOPs / 2)
        net = net.to(dev)
        lat = thr = float("nan")
        if dev.type == "cuda":
            with torch.no_grad(), torch.autocast("cuda"):
                x1 = torch.randn(1, 3, 224, 224, device=dev)
                for _ in range(10): net(x1)
                torch.cuda.synchronize(); t = time.time()
                for _ in range(50): net(x1)
                torch.cuda.synchronize(); lat = (time.time() - t) / 50 * 1000
                xb = torch.randn(64, 3, 224, 224, device=dev)
                for _ in range(3): net(xb)
                torch.cuda.synchronize(); t = time.time()
                for _ in range(10): net(xb)
                torch.cuda.synchronize(); thr = 640 / (time.time() - t)
        rows.append(dict(model=m, params_M=round(params, 2), GFLOPs=round(gflops, 2),
                         latency_ms_bs1=round(lat, 2), throughput_img_s_bs64=round(thr, 1)))
        print(rows[-1], flush=True)
        del net; torch.cuda.empty_cache() if dev.type == "cuda" else None
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "efficiency.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def gradcam(a):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.csv); classes = sorted(df.cls.unique())
    te = df[(df[a.split_col] == "test") & (df.aug == "original")]
    pick = te.groupby("cls").head(2)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def swin_reshape(t):  # timm Swin block outputs: B,H,W,C (new timm) or B,L,C (old timm)
        if isinstance(t, (tuple, list)):
            t = t[0]
        if t.dim() == 3:
            s = int(round(t.shape[1] ** 0.5))
            t = t.reshape(t.shape[0], s, s, t.shape[2])
        return t.permute(0, 3, 1, 2)

    specs = []  # (title, model_name, layer_getter, reshape)
    specs.append(("ResNet152", "cnn", lambda n: [n.layer4[-1]], None))
    specs.append(("Swin-T", "swin", lambda n: [n.layers[-1].blocks[-1].norm2], swin_reshape))
    specs.append(("TomSwinNet: CNN branch", "tomswinnet", lambda n: [n.cnn.layer4[-1]], None))
    specs.append(("TomSwinNet: Swin branch", "tomswinnet", lambda n: [n.swin.layers[-1].blocks[-1].norm2], swin_reshape))
    imgs = [Image.open(os.path.join(a.data_root, p)).convert("RGB") for p in pick.path]
    rgb = [np.asarray(im.resize((224, 224))).astype(np.float32) / 255 for im in imgs]
    xs = torch.stack([tf(im) for im in imgs]).to(dev)
    fig, ax = plt.subplots(len(imgs), len(specs) + 1, figsize=(3 * (len(specs) + 1), 3 * len(imgs)))
    for r in range(len(imgs)):
        ax[r, 0].imshow(rgb[r]); ax[r, 0].set_title(pick.cls.iloc[r], fontsize=9)
    preds = {}
    for c, (title, m, layers, reshape) in enumerate(specs, start=1):
        ck = os.path.join(a.ckpt_dir, f"{m}_{a.split_col}_seed42.pt")
        net = build(m, len(classes), pretrained=False)
        net.load_state_dict(torch.load(ck, map_location="cpu")); net = net.to(dev).eval()
        with torch.no_grad():
            preds[m] = net(xs).argmax(1).cpu().numpy()
        cam = GradCAM(model=net, target_layers=layers(net), reshape_transform=reshape)
        g = cam(input_tensor=xs, targets=None)
        for r in range(len(imgs)):
            ax[r, c].imshow(show_cam_on_image(rgb[r], g[r], use_rgb=True))
            ax[r, c].set_title(f"{title}\npred: {classes[preds[m][r]]}", fontsize=8)
        del net, cam; torch.cuda.empty_cache() if dev.type == "cuda" else None
    for x in ax.ravel():
        x.axis("off")
    plt.tight_layout(); f = os.path.join(a.out, "gradcam_d2_fold0.png"); plt.savefig(f, dpi=150)
    print("saved", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["profile", "gradcam"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--csv"); ap.add_argument("--data_root", default=".")
    ap.add_argument("--ckpt_dir", default="results"); ap.add_argument("--split_col", default="cv0")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    profile(a) if a.task == "profile" else gradcam(a)
