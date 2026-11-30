"""Vẽ sơ đồ kiến trúc bậc 4 (ResNet50 fine-tune conv5 + CBAM) cho phụ lục.

Chạy: python report/make_arch_figure.py  ->  results/figures/arch_step4.png và .pdf
Tên layer, kích thước tensor và số tham số lấy đúng theo src/models.py (build_step(4)).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"

C = {"io": "#e8eef6", "frozen": "#d9dde3", "train": "#f6d7b0", "ca": "#cfe3f7",
     "sa": "#d6efd2", "head": "#f1e0f5", "edge": "#33415c", "tap": "#d9534f"}

fig, ax = plt.subplots(figsize=(13, 6.4))
ax.set_xlim(0, 130)
ax.set_ylim(0, 64)
ax.axis("off")


def box(x, y, w, h, text, color, size=8.5, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec=C["edge"], lw=1.1, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2, label=None, color=None, rad=0.0, dy=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.2, color=color or C["edge"],
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom",
                fontsize=7.5, color="#44506a", style="italic")


# ---------------- hàng trên: input -> ResNet50
ax.text(2, 61.5, "Step 4: ResNet50 (fine-tuned conv5) + CBAM", fontsize=12, fontweight="bold")
box(2, 44, 12, 11, "MRI slice\n224×224×3\n(pixel 0–255)", C["io"])
box(18, 44, 13, 11, "resnet50.\npreprocess_input\n(inside the model)", C["io"], size=8)
for i, (t, sh) in enumerate([("conv1 + pool", "56×56×64"), ("conv2_x", "56×56×256"),
                             ("conv3_x", "28×28×512"), ("conv4_x", "14×14×1024")]):
    box(35 + i * 13.5, 44, 11.5, 11, f"{t}\n{sh}\nfrozen", C["frozen"], size=8)
box(89, 44, 13, 11, "conv5_x\n7×7×2048\nfine-tuned\n(BN frozen)", C["train"], size=8, bold=False)
box(107, 44, 20, 11, "Feature map F\n7×7×2048\n(conv5_block3_out)", C["io"], size=8.5)
ax.add_patch(FancyBboxPatch((33.5, 41.5), 70, 16.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                            fc="none", ec="#8a94a6", lw=1, ls="--"))
ax.text(68.5, 59.0, "ResNet50 backbone, ImageNet weights (23.59 M params)", ha="center",
        fontsize=8.5, color="#44506a")
for x1, x2 in [(14.4, 17.6), (31.4, 34.6), (46.9, 48.1), (60.4, 61.6), (73.9, 75.1),
               (87.4, 88.6), (102.4, 106.6)]:
    arrow(x1, 49.5, x2, 49.5)

# ---------------- hàng dưới: CBAM
ax.add_patch(FancyBboxPatch((2, 5), 86, 31, boxstyle="round,pad=0.3,rounding_size=1.5",
                            fc="#fbfcfe", ec="#8a94a6", lw=1, ls="--"))
ax.text(13, 34.3, "CBAM block (Woo et al., 2018), ratio r = 16, kernel 7×7", fontsize=9,
        fontweight="bold", color="#44506a")
# channel attention
box(4, 22, 12, 7, "GAP\n1×1×2048", C["ca"], size=8)
box(4, 12, 12, 7, "GMP\n1×1×2048", C["ca"], size=8)
box(19.5, 15.5, 16.5, 10, "Shared MLP\n2048 → 128 → 2048\nReLU, 526,464 params", C["ca"], size=7.6)
box(39, 16.5, 11, 8, "add +\nsigmoid\nMc 1×1×2048", C["ca"], size=8)
box(54, 16.5, 12, 8, "F' = Mc ⊗ F\n7×7×2048\ncbam_ca_out", C["ca"], size=8)
arrow(16.4, 25.5, 19.1, 22.5)
arrow(16.4, 15.5, 19.1, 18.5)
arrow(36.6, 20.5, 38.6, 20.5)
arrow(50.4, 20.5, 53.6, 20.5)
ax.text(26, 8.0, "channel attention: which feature channels matter", ha="center",
        fontsize=7.5, color="#44506a", style="italic")
# spatial attention
box(70, 25, 16, 7, "mean & max over\nchannels → 7×7×2", C["sa"], size=8)
box(70, 15.5, 16, 7, "Conv 7×7, 1 filter\nsigmoid, 99 params", C["sa"], size=8)
box(70, 6.5, 16, 7, "F'' = Ms ⊗ F'\n7×7×2048\ncbam_out", C["sa"], size=8, bold=True)
arrow(66.4, 22.5, 69.6, 27.0)
arrow(78, 24.6, 78, 22.9)
arrow(78, 15.1, 78, 13.9)
ax.text(78, 33.2 - 0.0, "", fontsize=1)
ax.text(78, 34.3, "spatial attention: where to look", ha="center", va="center", fontsize=7.5,
        color="#44506a", style="italic")
# F -> CBAM
ax.plot([117, 117, 10, 10], [43.6, 39.0, 39.0, 36.6], color=C["edge"], lw=1.2)
arrow(10, 36.6, 10, 29.6)
ax.text(64, 39.6, "F enters CBAM (and is reweighted: F' = Mc ⊗ F)", ha="center", va="bottom",
        fontsize=7.5, color="#44506a", style="italic")

# ---------------- head + output
box(96, 25, 13, 7, "GAP\n2048", C["head"], size=8)
box(96, 16, 13, 7, "BatchNorm\n+ Dropout 0.3", C["head"], size=8)
box(96, 6.5, 13, 7.5, "Dense(4) softmax\n8,196 params", C["head"], size=8)
box(113, 6.5, 15, 25.5, "P(class)\n\nglioma\nmeningioma\nno tumour\npituitary", C["io"], size=8.5)
arrow(86.4, 10.0, 95.6, 28.5, rad=-0.25)
arrow(102.5, 24.6, 102.5, 23.4)
arrow(102.5, 15.6, 102.5, 14.4)
arrow(109.4, 10.2, 112.6, 10.2)
ax.text(96, 34.0, "Classification head", fontsize=9, fontweight="bold", color="#44506a")

# Grad-CAM tap
ax.annotate("Grad-CAM layer (7×7 heat map,\nupsampled to 224×224)", xy=(69.6, 10.0), xytext=(55, 10.0),
            fontsize=7.8, color=C["tap"], ha="center", va="center",
            arrowprops=dict(arrowstyle="-|>", color=C["tap"], lw=1.2))

ax.text(128, 0.5, "Total 24,130,663 params; trainable in step 4: conv5_x, CBAM and head",
        ha="right", fontsize=8, color="#44506a")

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"arch_step4.{ext}", dpi=220, bbox_inches="tight")
print("saved", OUT / "arch_step4.png")
