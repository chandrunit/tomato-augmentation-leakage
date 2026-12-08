"""Figure 1 (v2): (A) leaky vs clean accuracy per dataset with jitter; (B) per-model dumbbell, gap = inflation.
Taiwan: seed 42, 5-fold pooled, nine models. NPD / Tomato-Village: mean over seeds 42-44, four core models.
NPD ConvNeXt-T leaky includes the under-trained seed-43 run (marked)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
D = {
 "Taiwan": {"Swin-T": (99.76, 85.37), "TomSwinNet-gated": (99.70, 85.05), "ConvNeXt-T": (99.70, 85.05),
            "TomSwinNet-attention": (99.80, 84.24), "TomSwinNet": (99.76, 83.76), "MaxViT-T": (99.88, 83.76),
            "EfficientNet-B4": (99.86, 80.71), "TomSwinNet-sequential": (99.86, 80.55), "ResNet152": (99.80, 80.06)},
 "New Plant Diseases": {"ResNet152": (99.83, 99.66), "Swin-T": (99.81, 99.54), "ConvNeXt-Tᵃ": (99.57, 99.72), "TomSwinNet": (99.77, 99.56)},
 "Tomato-Village": {"ResNet152": (96.82, 69.35), "Swin-T": (96.82, 70.52), "ConvNeXt-T": (97.25, 68.55), "TomSwinNet": (96.75, 71.60)},
}
CORE = {"ResNet152", "Swin-T", "ConvNeXt-T", "ConvNeXt-Tᵃ", "TomSwinNet"}
LK, CL, INK, MUTED, GRID = "#C2410C", "#1D4ED8", "#1F2937", "#6B7280", "#E5E7EB"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})
fig = plt.figure(figsize=(11, 6.6), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=0.5)
# ---- A
ax = fig.add_subplot(gs[0]); rng = np.random.default_rng(0)
for i, (ds, mods) in enumerate(D.items()):
    L = np.array([v[0] for v in mods.values()]); C = np.array([v[1] for v in mods.values()])
    jx = rng.uniform(-0.09, 0.09, len(L))
    ax.scatter(i - 0.17 + jx, L, marker="^", s=46, color=LK, edgecolor="white", linewidth=0.8, zorder=3, label="Leaky split" if i == 0 else None)
    ax.scatter(i + 0.17 + jx, C, marker="o", s=40, color=CL, edgecolor="white", linewidth=0.8, zorder=3, label="Clean split" if i == 0 else None)
    for x, v in ((i - 0.17, L.mean()), (i + 0.17, C.mean())):
        ax.hlines(v, x - 0.13, x + 0.13, color=INK, linewidth=1.6, zorder=4)
    ax.text(i, 102.6, f"+{L.mean() - C.mean():.1f}", ha="center", fontsize=9, color=INK, fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels(["Taiwan\n(9 models,\nseed 42)", "New Plant\nDiseases\n(4 models,\n3 seeds)", "Tomato-\nVillage\n(4 models,\n3 seeds)"], fontsize=7.8)
ax.set_ylim(60, 104.5); ax.set_ylabel("Test accuracy (%)"); ax.set_xlim(-0.55, 2.55)
ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower left", fontsize=8)
ax.set_title("A  By dataset (bar = mean; top = mean inflation)", loc="left", fontsize=9.5, color=INK, fontweight="bold")
# ---- B (dumbbell)
bx = fig.add_subplot(gs[1]); y = 0.4; yt, yl = [], []
for ds, mods in D.items():
    order = sorted(mods.items(), key=lambda kv: -kv[1][1])
    bx.text(59.2, y + 0.35, ds, fontsize=8.8, fontweight="bold", color=INK, va="bottom", ha="left")
    y += 0.9
    for m, (l, c) in order:
        bx.hlines(y, c, l, color="#9CA3AF", linewidth=1.6, zorder=1)
        bx.scatter(c, y, marker="o", s=34, color=CL, edgecolor="white", linewidth=0.8, zorder=3)
        bx.scatter(l, y, marker="^", s=40, color=LK, edgecolor="white", linewidth=0.8, zorder=3)
        bx.text(101.0, y, f"{l - c:+.1f}", va="center", fontsize=7.8, color=INK)
        yt.append(y); yl.append(m + ("  ★" if (m in CORE and ds == "Taiwan") else "")); y += 1
    y += 0.6
bx.set_yticks(yt); bx.set_yticklabels(yl, fontsize=8); bx.invert_yaxis()
bx.set_xlim(59, 104); bx.set_xlabel("Test accuracy (%)")
bx.grid(axis="x", color=GRID, linewidth=0.6); bx.set_axisbelow(True)
for s in ("top", "right", "left"): bx.spines[s].set_visible(False)
bx.tick_params(axis="y", length=0)
bx.text(101.0, 0.1, "Inflation", fontsize=7.8, color=MUTED, fontweight="bold")
bx.set_title("B  By model: clean (●) to leaky (▲)", loc="left", fontsize=9.5, color=INK, fontweight="bold")
fig.text(0.01, 0.005, "★ core model (run on all three datasets).  ᵃ includes one under-trained leaky run (seed 43, 99.08%); without it ConvNeXt-T leaky = 99.81%.  New Plant Diseases markers overlap because both accuracies lie at 99.5\u201399.9%.",
         fontsize=7.5, color=MUTED)
fig.savefig("PaperA_fig1_v2.png", bbox_inches="tight", facecolor="white"); print("saved")
