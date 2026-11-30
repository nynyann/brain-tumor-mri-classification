"""Metric phân loại, đo hiệu năng (Params, size, FLOPs, FPS) và lưu kết quả ra results/*.json."""
import json
import os
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from .data import CLASSES


# ---------------------------------------------------------------- Phân loại
def classification_metrics(y_true, y_prob, classes=CLASSES):
    """y_true: chỉ số lớp (N,); y_prob: xác suất softmax (N, 4).

    Trả về dict: accuracy, macro_f1, roc_auc (one-vs-rest, macro), per_class P/R/F1/support,
    confusion_matrix (hàng = nhãn thật, cột = dự đoán).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob, labels=labels, multi_class="ovr", average="macro")),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def predict(model, ds):
    """Chạy model trên tf.data (không xáo trộn). Trả về (y_true chỉ số lớp, y_prob)."""
    y_true, y_prob = [], []
    for x, y in ds:
        y_prob.append(model(x, training=False).numpy())
        y_true.append(np.argmax(y.numpy(), axis=1))
    return np.concatenate(y_true), np.concatenate(y_prob)


# ---------------------------------------------------------------- Hiệu năng
def count_flops(model, img_size=224):
    """Số FLOPs cho 1 ảnh (batch 1), đếm bằng TF profiler. FLOPs ≈ 2 x MACs."""
    from tensorflow.python.framework.convert_to_constants import \
        convert_variables_to_constants_v2_as_graph
    f = tf.function(lambda x: model(x, training=False))
    cf = f.get_concrete_function(tf.TensorSpec([1, img_size, img_size, 3], tf.float32))
    _, graph_def = convert_variables_to_constants_v2_as_graph(cf)
    with tf.Graph().as_default() as g:
        tf.compat.v1.import_graph_def(graph_def, name="")
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts["output"] = "none"                               # không in bảng dài ra màn hình
        info = tf.compat.v1.profiler.profile(graph=g, run_meta=tf.compat.v1.RunMetadata(),
                                             cmd="op", options=opts)
    return int(info.total_float_ops)


def measure_speed(model, n_warmup=20, n_runs=200, img_size=224):
    """Thời gian suy luận batch 1 (không tính đọc ảnh). Trả về (ms/ảnh, FPS).

    Model được biên dịch thành graph bằng tf.function trước khi đo; nếu gọi model(x) ở chế độ
    eager thì phần lớn thời gian là overhead Python của từng layer, không phải thời gian tính.
    """
    infer = tf.function(lambda t: model(t, training=False))
    x = tf.constant(np.random.rand(1, img_size, img_size, 3).astype("float32") * 255)
    for _ in range(n_warmup):                                 # chạy nháp: biên dịch graph + làm nóng GPU
        infer(x).numpy()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        infer(x).numpy()                                      # .numpy() để chờ GPU chạy xong
    ms = (time.perf_counter() - t0) / n_runs * 1000
    return ms, 1000 / ms


def device_name():
    """Tên GPU (vd 'Tesla T4'), hoặc 'CPU' nếu không có GPU."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return "CPU"
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")


def efficiency_metrics(model, model_path=None, img_size=224):
    """Params, kích thước file (MB), FLOPs, ms/ảnh, FPS và tên thiết bị đo."""
    ms, fps = measure_speed(model, img_size=img_size)
    return {
        "params": int(model.count_params()),
        "size_mb": os.path.getsize(model_path) / 2**20 if model_path else None,
        "flops": count_flops(model, img_size),
        "ms_per_image": float(ms),
        "fps": float(fps),
        "device": device_name(),
        "batch_size": 1,
    }


# ---------------------------------------------------------------- Lưu kết quả
def save_metrics(metrics, step, seed, results_dir="results"):
    """Lưu dict ra results/metrics_<step>_seed<k>.json (vd step='step4', seed=0)."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"metrics_{step}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return path


def load_metrics(step, seed, results_dir="results"):
    """Đọc lại file metrics_<step>_seed<k>.json."""
    with open(os.path.join(results_dir, f"metrics_{step}_seed{seed}.json"), encoding="utf-8") as f:
        return json.load(f)
