"""Hàm dùng chung cho các trang Streamlit: đường dẫn, đọc kết quả, load model, giao diện."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = Path(os.environ.get("BRISC_RESULTS", ROOT / "results"))   # đổi được để test
FIGURES = RESULTS / "figures"
MODELS = Path(os.environ.get("BRISC_MODELS", ROOT / "models"))
SAMPLES = ROOT / "app" / "samples"

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "no_tumor": "No tumour",
               "pituitary": "Pituitary"}
MODEL_INFO = {
    "step0": ("Step 0 · CNN from scratch", "Baseline"),
    "step1": ("Step 1 · ResNet50 frozen", "+ Transfer learning"),
    "step2": ("Step 2 · ResNet50 fine-tuned", "+ Fine-tuning conv5"),
    "step3": ("Step 3 · ResNet50-FT + CA", "+ Channel attention"),
    "step4": ("Step 4 · ResNet50-FT + CBAM", "+ Spatial attention (proposed)"),
    "effb0_frozen": ("EfficientNetB0 frozen", "Comparison backbone, head only"),
    "effb0": ("EfficientNetB0 fine-tuned", "Comparison backbone"),
    "effb0_cbam": ("EfficientNetB0-FT + CBAM", "Comparison backbone + CBAM"),
}
LADDER = ["step0", "step1", "step2", "step3", "step4"]
ORDER = LADDER + ["effb0_frozen", "effb0", "effb0_cbam"]
PALETTE = {"step0": "#9aa5b1", "step1": "#7ba3cc", "step2": "#3d7ab8", "step3": "#2b5f99",
           "step4": "#d9534f", "effb0_frozen": "#c5dcc5", "effb0": "#8fbf8f", "effb0_cbam": "#3f8f5f"}

DISCLAIMER = ("This tool is a course project for research and education only. It is not a medical "
              "device and must not be used for clinical diagnosis.")


def page_setup(title, icon="🧠"):
    st.set_page_config(page_title=f"{title} · Brain Tumor MRI", page_icon=icon, layout="wide")
    st.markdown("""
        <style>
        .block-container {padding-top: 2rem; max-width: 1200px;}
        div[data-testid="stMetric"] {background: rgba(61,122,184,0.07); border-radius: 10px;
                                     padding: 0.6rem 0.9rem;}
        .disclaimer {font-size: 0.85rem; padding: 0.6rem 0.9rem; border-radius: 8px;
                     border-left: 4px solid #d9534f; background: rgba(217,83,79,0.08);}
        </style>""", unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer">⚠️ {DISCLAIMER}</div>', unsafe_allow_html=True)
    st.title(title)


def label(name):
    return MODEL_INFO.get(name, (name, ""))[0]


# ---------------------------------------------------------------- Kết quả
@st.cache_data
def load_runs():
    """Đọc mọi results/metrics_<model>_seed<s>.json -> list dict."""
    runs = []
    for f in sorted(RESULTS.glob("metrics_*_seed*.json")):
        with open(f, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def runs_table(runs):
    """Bảng phẳng: một dòng mỗi (model, seed)."""
    rows = []
    for r in runs:
        g = r.get("gradcam", {}).get("all", {})
        e = r.get("efficiency", {})
        rows.append({"model": r["model"], "seed": r["seed"],
                     "accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"],
                     "roc_auc": r["test"]["roc_auc"], "params": r["params"],
                     "iou_cam": g.get("iou"), "hit": g.get("hit"), "energy": g.get("energy"),
                     "cross_macro_f1": r.get("cross", {}).get("macro_f1"),
                     "gflops": e["flops"] / 1e9 if e.get("flops") else None,
                     "fps": e.get("fps"), "ms": e.get("ms_per_image"), "size_mb": e.get("size_mb"),
                     "device": e.get("device"), "epochs": r.get("epochs_trained")})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["order"] = df.model.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
        df = df.sort_values(["order", "seed"]).drop(columns="order")
    return df


@st.cache_data
def load_json(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_csv(name):
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def no_results(what="results"):
    st.info(f"No {what} yet. Run the Colab notebooks and copy `results/` into the project folder.")


# ---------------------------------------------------------------- Model
# Model demo để trên Google Drive (ai có link đều tải được). Bản deploy trên Streamlit Cloud
# không có models/ (file .keras không đưa lên GitHub) nên tải về ở lần chạy đầu.
REMOTE_MODELS = {
    "step4": "1J5ux4JJalgiflUU3XlXJf68Y6SkI1Ou9",   # step4_seed0.keras (model đề xuất)
    "step2": "1X5PbSmdoJ_VtDAusxabls1MMI46VvEid",   # step2_seed0.keras (để so sánh)
}


@st.cache_resource(show_spinner="Downloading model weights (first start only, about 1 minute)…")
def fetch_remote_models():
    """Tải các model trong REMOTE_MODELS về models/ nếu chưa có. Trả về tên model đã tải."""
    import urllib.request
    import zipfile
    if os.environ.get("BRISC_NO_DOWNLOAD"):
        return []
    MODELS.mkdir(parents=True, exist_ok=True)
    got = []
    for name, file_id in REMOTE_MODELS.items():
        if any(MODELS.glob(f"{name}_seed*.keras")):
            continue
        dst = MODELS / f"{name}_seed0.keras"
        tmp = MODELS / f"{name}_seed0.part"
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        try:
            urllib.request.urlretrieve(url, tmp)
            if zipfile.is_zipfile(tmp):              # file .keras là zip; trang lỗi HTML thì bỏ
                tmp.replace(dst)
                got.append(name)
        except OSError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    return got


def available_models():
    """{tên model: đường dẫn .keras}, ưu tiên seed 0."""
    fetch_remote_models()
    out = {}
    for name in ORDER:
        files = sorted(MODELS.glob(f"{name}_seed*.keras"))
        if files:
            out[name] = files[0]
    return out


@st.cache_resource(show_spinner="Loading model…")
def load_model(path):
    from src.models import load_trained          # đăng ký layer ChannelPool
    return load_trained(str(path))


def prepare_image(file_or_path, img_size=224):
    """Đọc ảnh (upload hoặc đường dẫn) -> (ảnh 224x224x3 float 0-255, ảnh gốc RGB uint8).

    Resize bằng tf.image.resize giống hệt lúc train (src/data.py).
    """
    import tensorflow as tf
    raw = Path(file_or_path).read_bytes() if isinstance(file_or_path, (str, Path)) else file_or_path.getvalue()
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    x = tf.round(tf.image.resize(img, (img_size, img_size)))   # giống pipeline train (uint8)
    return x.numpy().astype(np.float32), img.numpy()


@st.cache_data
def load_samples():
    p = SAMPLES / "samples.csv"
    return pd.read_csv(p) if p.exists() else None
