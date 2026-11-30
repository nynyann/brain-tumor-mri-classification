"""Đọc data BRISC 2025 từ brisc_splits.csv và tạo tf.data cho train / val / test.

Ảnh được trả về ở dải 0-255 (float32). Việc chuẩn hoá nằm TRONG model
(Rescaling ở bậc 0, preprocess_input ở bậc 1-4) để Streamlit chỉ cần đưa ảnh thô vào.
"""
import os

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
PLANES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}   # mã mặt cắt trong tên file BRISC
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

BRISC_ID = "briscdataset/brisc2025"
NICK_ID = "masoudnickparvar/brain-tumor-mri-dataset"


def set_seed(seed):
    """Cố định seed cho Python, NumPy và TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    keras.utils.set_random_seed(seed)


def download_data():
    """Tải 2 bộ data bằng kagglehub, trả về (thư mục BRISC, thư mục Nickparvar)."""
    import kagglehub
    return kagglehub.dataset_download(BRISC_ID), kagglehub.dataset_download(NICK_ID)


def load_splits(csv_path, root):
    """Đọc CSV từ notebook 00 và ghép thư mục gốc kagglehub vào đường dẫn tương đối.

    Thêm cột: path, mask_path (None nếu không có mask), y (chỉ số lớp).
    Dùng được cho cả brisc_splits.csv và nickparvar_cross_test_clean.csv.
    """
    df = pd.read_csv(csv_path)
    df["path"] = [os.path.join(root, p) for p in df["rel_path"]]
    if "rel_mask" in df.columns:
        df["mask_path"] = [os.path.join(root, p) if isinstance(p, str) else None
                           for p in df["rel_mask"]]
    if "plane" in df.columns:                              # 'ax' -> 'axial', ...
        df["plane"] = df["plane"].map(PLANES).fillna(df["plane"])
    df["y"] = df["label"].map(CLASSES.index)
    return df


def build_augmenter(seed=None):
    """Augmentation chỉ dùng cho train: xoay ±10°, zoom ±10%, dịch ±5%, lật ngang, contrast ±10%."""
    return keras.Sequential([
        layers.RandomRotation(10 / 360, fill_mode="constant", seed=seed),
        layers.RandomZoom(0.1, fill_mode="constant", seed=seed),
        layers.RandomTranslation(0.05, 0.05, fill_mode="constant", seed=seed),
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomContrast(0.1, seed=seed),
    ], name="augment")


def _decode(path, img_size=IMG_SIZE):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (img_size, img_size))       # ảnh xám -> 3 kênh giống nhau
    return tf.cast(img, tf.float32)


def make_dataset(df, training=False, batch_size=BATCH_SIZE, seed=None, img_size=IMG_SIZE,
                 cache=True):
    """tf.data trả về (ảnh 224x224x3 dải 0-255, nhãn one-hot 4 lớp).

    training=True: xáo trộn + augmentation. training=False: giữ nguyên thứ tự của df
    (để ghép dự đoán với cột plane, tumor_size... khi phân tích lỗi).
    cache=True: giữ ảnh đã resize (uint8) trong RAM sau epoch đầu -> các epoch sau nhanh hơn.
    """
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["y"].values))
    ds = ds.map(lambda p, y: (tf.cast(tf.round(_decode(p, img_size)), tf.uint8), y),
                num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()                                     # ~0.6 GB cho tập train
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), tf.one_hot(y, len(CLASSES))),
                num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    if training:
        aug = build_augmenter(seed)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def make_splits(df, batch_size=BATCH_SIZE, seed=None):
    """Tạo 3 dataset train / val / test từ bảng brisc_splits đã load."""
    return (make_dataset(df[df.split == "train"], True, batch_size, seed),
            make_dataset(df[df.split == "val"], False, batch_size),
            make_dataset(df[df.split == "test"], False, batch_size))


def load_image(path, img_size=IMG_SIZE):
    """Đọc 1 ảnh thành mảng NumPy (img_size, img_size, 3), dải 0-255. Dùng cho Grad-CAM / app."""
    return _decode(path, img_size).numpy()


def load_mask(path):
    """Đọc mask ở kích thước gốc (uint8, 0-255). Trả về None nếu ảnh không có mask."""
    if not isinstance(path, str):
        return None
    m = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
    return m.numpy()[..., 0]
