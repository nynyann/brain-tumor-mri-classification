"""Train một model, đánh giá trên test set và lưu mọi kết quả. Dùng chung cho notebook 01 và 02."""
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from .data import CLASSES
from .metrics import classification_metrics, device_name, predict, save_metrics
from .models import compile_model, make_callbacks, save_clean
from .plots import plot_confusion, plot_history


def fit_evaluate(model, name, seed, lr, epochs, data, test_df, dirs, extra=None, es_start=0):
    """Train `model` (đã build, đã đặt trainable), load checkpoint val_loss thấp nhất, đánh giá trên test.

    data: (train_ds, val_ds, test_ds); test_df: bảng ảnh test cùng thứ tự với test_ds.
    dirs: dict có 'results', 'figures', 'models', 'ckpt'.
    Lưu: metrics_<name>_seed<s>.json, preds_<name>_seed<s>.csv, figures/curves_*, figures/cm_*,
    models/<name>_seed<s>.keras. Trả về (model, dict kết quả).
    """
    train_ds, val_ds, test_ds = data
    compile_model(model, lr)
    n_train = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    print(f"=== {name} | seed {seed} | params {model.count_params():,} | trainable {n_train:,} ===")

    ckpt = os.path.join(dirs["ckpt"], f"{name}_seed{seed}.weights.h5")
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     callbacks=make_callbacks(ckpt, es_start=es_start), verbose=2)
    train_time = time.time() - t0
    model.load_weights(ckpt)                                  # weight có val_loss thấp nhất

    y_true, y_prob = predict(model, test_ds)
    test = classification_metrics(y_true, y_prob)
    history = {k: [float(x) for x in v] for k, v in hist.history.items()}
    out = {
        "model": name, "seed": seed, **(extra or {}),
        "eval_set": f"BRISC official test ({len(y_true)} images)",
        "test": test,
        "params": int(model.count_params()), "trainable_params": n_train,
        "lr": lr, "max_epochs": epochs, "early_stopping_start_epoch": es_start,
        "epochs_trained": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "best_val_loss": float(min(history["val_loss"])),
        "train_time_s": float(train_time),
        "device": device_name(), "tf_version": tf.__version__,
        "history": history,
    }
    save_metrics(out, name, seed, dirs["results"])
    save_clean(model, os.path.join(dirs["models"], f"{name}_seed{seed}.keras"))

    preds = pd.DataFrame(y_prob, columns=CLASSES)
    preds.insert(0, "y_true", y_true)
    preds.insert(0, "rel_path", test_df["rel_path"].values)
    preds.to_csv(os.path.join(dirs["results"], f"preds_{name}_seed{seed}.csv"), index=False)

    plot_history(history, f"{name} – seed {seed}",
                 os.path.join(dirs["figures"], f"curves_{name}_seed{seed}.png"))
    plot_confusion(test["confusion_matrix"], f"{name} – test (seed {seed})",
                   os.path.join(dirs["figures"], f"cm_{name}_seed{seed}.png"))
    print(f"{name} seed {seed}: test acc {test['accuracy']:.4f} | macro-F1 {test['macro_f1']:.4f} "
          f"| {out['epochs_trained']} epoch, {train_time / 60:.1f} phút")
    return model, out


def summarize(results_dir, prefix):
    """Đọc mọi metrics_<prefix>*.json -> (bảng từng lần chạy, bảng mean ± std theo model)."""
    import json
    rows = []
    for f in sorted(os.listdir(results_dir)):
        if f.startswith(f"metrics_{prefix}") and f.endswith(".json"):
            with open(os.path.join(results_dir, f), encoding="utf-8") as fh:
                r = json.load(fh)
            rows.append({"model": r["model"], "seed": r["seed"],
                         "acc": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"],
                         "roc_auc": r["test"]["roc_auc"], "params": r["params"],
                         "epochs": r["epochs_trained"], "train_min": r["train_time_s"] / 60})
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs
    runs = runs.sort_values(["model", "seed"]).reset_index(drop=True)
    summary = runs.groupby("model").agg(
        n_seeds=("seed", "count"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        auc_mean=("roc_auc", "mean"), params=("params", "first"))
    return runs, summary
