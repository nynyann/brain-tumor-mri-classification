"""Hình dùng chung cho các notebook: learning curve và confusion matrix."""
import os

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES


def plot_history(history, title, path=None):
    """Learning curve: loss và accuracy của train / val theo epoch."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = np.arange(1, len(history["loss"]) + 1)
    for k, a in zip(["loss", "accuracy"], ax):
        a.plot(ep, history[k], "o-", ms=3, label="train")
        a.plot(ep, history[f"val_{k}"], "o-", ms=3, label="val")
        a.set_xlabel("epoch"); a.set_title(k); a.grid(alpha=0.3); a.legend()
    best = int(np.argmin(history["val_loss"])) + 1
    ax[0].axvline(best, color="gray", ls="--", lw=1)          # epoch có val_loss thấp nhất
    fig.suptitle(title); fig.tight_layout()
    _save(fig, path)
    return fig


def plot_confusion(cm, title, path=None, classes=CLASSES):
    """Confusion matrix (hàng = nhãn thật, cột = dự đoán), có số lượng và % theo hàng."""
    cm = np.asarray(cm)
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)
    return fig


def _save(fig, path):
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
