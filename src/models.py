"""Các model của bậc thang (bậc 0-4) và EfficientNetB0 ± CBAM. Bám theo report/appendix.tex, Phụ lục G.

Mọi model nhận ảnh 224x224x3 ở dải 0-255; chuẩn hoá nằm trong model.
"""
import os

import keras
from keras import applications as A
from keras import layers, regularizers

N_CLASSES = 4
IMG_SIZE = 224

# Learning rate và số epoch tối đa cho từng giai đoạn (CLAUDE.md)
TRAIN_CONFIG = {
    # CNN từ đầu. es_start=10: EarlyStopping chỉ bắt đầu theo dõi từ epoch 10, vì val_loss
    # của CNN mới khởi tạo dao động rất mạnh ở các epoch đầu (BatchNorm chưa ổn định);
    # với patience 5, seed 1 đã bị dừng ở epoch 6 khi model chưa học xong.
    0: {"lr": 1e-3, "epochs": 50, "es_start": 10},
    1: {"lr": 1e-3, "epochs": 10},   # chỉ train head, backbone đóng băng
    2: {"lr": 1e-5, "epochs": 30},   # fine-tune conv5
    3: {"lr": 1e-5, "epochs": 30},
    4: {"lr": 1e-5, "epochs": 30},
}


# ---------------------------------------------------------------- Bậc 0
def build_cnn(n_classes=N_CLASSES, img_size=IMG_SIZE):
    """CNN 4 khối (32-64-128-256) + GAP, train từ đầu. Tổng 654,276 params."""
    inp = layers.Input((img_size, img_size, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    for i, f in enumerate([32, 64, 128, 256], start=1):
        x = layers.Conv2D(f, 3, padding="same", activation="relu",
                          kernel_regularizer=regularizers.l2(1e-3), name=f"conv{i}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(layers.Dense(512, activation="relu")(x))
    x = layers.Dropout(0.3)(layers.Dense(256, activation="relu")(x))
    out = layers.Dense(n_classes, activation="softmax", name="head")(x)
    return keras.Model(inp, out, name="cnn_scratch")


# ---------------------------------------------------------------- CBAM
@keras.saving.register_keras_serializable(package="brisc")
class ChannelPool(layers.Layer):
    """Lấy trung bình hoặc max theo trục kênh: (H, W, C) -> (H, W, 1).

    Dùng layer riêng thay cho Lambda để file .keras load lại được ở Streamlit.
    """

    def __init__(self, mode="mean", **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, x):
        if self.mode == "mean":
            return keras.ops.mean(x, axis=-1, keepdims=True)
        return keras.ops.max(x, axis=-1, keepdims=True)

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


def cbam_block(x, ratio=16, kernel_size=7, use_spatial=True, name="cbam"):
    """CBAM (Woo et al., 2018). use_spatial=False -> chỉ channel attention (bậc 3)."""
    ch = x.shape[-1]
    # Channel attention: MLP dùng chung cho nhánh AvgPool và MaxPool
    mlp1 = layers.Dense(ch // ratio, activation="relu", name=f"{name}_mlp1")
    mlp2 = layers.Dense(ch, name=f"{name}_mlp2")
    avg = mlp2(mlp1(layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)))
    mx = mlp2(mlp1(layers.GlobalMaxPooling2D(name=f"{name}_gmp")(x)))
    ca = layers.Activation("sigmoid", name=f"{name}_ca")(layers.Add()([avg, mx]))
    x = layers.Multiply(name=f"{name}_ca_out")([x, layers.Reshape((1, 1, ch))(ca)])
    if not use_spatial:                                       # bậc 3
        return x
    # Spatial attention: conv 7x7 trên [mean; max] theo kênh
    avg_sp = ChannelPool("mean", name=f"{name}_sp_mean")(x)
    max_sp = ChannelPool("max", name=f"{name}_sp_max")(x)
    sa = layers.Conv2D(1, kernel_size, padding="same", activation="sigmoid",
                       name=f"{name}_sa")(layers.Concatenate()([avg_sp, max_sp]))
    return layers.Multiply(name=f"{name}_out")([x, sa])       # bậc 4


def _head(x, n_classes):
    """Head chung cho bậc 1-4 và EfficientNet: GAP -> BN -> Dropout(0.3) -> Dense softmax."""
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    return layers.Dense(n_classes, activation="softmax", name="head")(x)


# ---------------------------------------------------------------- Bậc 1-4
def build_step(step, n_classes=N_CLASSES, img_size=IMG_SIZE, weights="imagenet"):
    """Trả về (model, base). Bậc 0: base=None. Bậc 1-4: ResNet50 đóng băng (+ CBAM ở bậc 3, 4).

    Sau khi build bậc 2-4: copy_weights từ model bậc 1 rồi gọi unfreeze_conv5(base).
    """
    if step == 0:
        return build_cnn(n_classes, img_size), None
    inp = layers.Input((img_size, img_size, 3))
    base = A.ResNet50(include_top=False, weights=weights,
                      input_tensor=A.resnet50.preprocess_input(inp))
    base.trainable = False
    x = base.output                                           # (7, 7, 2048)
    if step == 3:
        x = cbam_block(x, use_spatial=False)
    elif step == 4:
        x = cbam_block(x)
    out = _head(x, n_classes)
    return keras.Model(inp, out, name=f"step{step}"), base


def unfreeze_conv5(base, prefixes=("conv5",)):
    """Mở khoá các layer có tên bắt đầu bằng prefixes; BatchNorm vẫn đóng băng.

    Nhớ compile lại model sau khi đổi trainable.
    """
    base.trainable = True
    for layer in base.layers:
        is_bn = isinstance(layer, layers.BatchNormalization)
        layer.trainable = layer.name.startswith(tuple(prefixes)) and not is_bn


# ---------------------------------------------------------------- EfficientNetB0
# Phần fine-tune của EfficientNetB0: 2 stage cuối + top_conv (tương ứng conv5 của ResNet50)
EFFNET_FT_PREFIXES = ("block6", "block7", "top")


def build_effnet(use_cbam=False, n_classes=N_CLASSES, img_size=IMG_SIZE, weights="imagenet"):
    """EfficientNetB0 (đã có sẵn chuẩn hoá bên trong) + CBAM tuỳ chọn + head chung. Trả về (model, base)."""
    inp = layers.Input((img_size, img_size, 3))
    base = A.EfficientNetB0(include_top=False, weights=weights, input_tensor=inp)
    base.trainable = False
    x = base.output                                           # (7, 7, 1280)
    if use_cbam:
        x = cbam_block(x)
    out = _head(x, n_classes)
    name = "effb0_cbam" if use_cbam else "effb0"
    return keras.Model(inp, out, name=name), base


# ---------------------------------------------------------------- Train helpers
def copy_weights(src, dst):
    """Copy weight từ model src sang dst theo tên layer (backbone + head của bậc 1 -> bậc 2-4).

    Layer CBAM không có trong src nên giữ khởi tạo ngẫu nhiên. Trả về số layer đã copy.
    """
    src_layers = {l.name: l for l in src.layers}
    n = 0
    for layer in dst.layers:
        s = src_layers.get(layer.name)
        if s is None or not layer.weights:
            continue
        if [w.shape for w in s.get_weights()] == [w.shape for w in layer.get_weights()]:
            layer.set_weights(s.get_weights())
            n += 1
    return n


def compile_model(model, lr):
    """Adam + categorical cross-entropy (labels one-hot)."""
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def make_callbacks(ckpt_path, patience_stop=5, patience_lr=3, es_start=0):
    """ModelCheckpoint (val_loss thấp nhất), EarlyStopping, ReduceLROnPlateau.

    ckpt_path đuôi '.weights.h5' -> chỉ lưu weight (nhẹ, không kèm trạng thái optimizer).
    es_start: EarlyStopping bắt đầu theo dõi từ epoch này (0 = ngay từ đầu).
    """
    weights_only = ckpt_path.endswith(".weights.h5")
    return [
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True,
                                        save_weights_only=weights_only),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience_stop,
                                      restore_best_weights=True, start_from_epoch=es_start),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=patience_lr),
    ]


def save_clean(model, path):
    """Lưu model .keras KHÔNG kèm trạng thái Adam (file nhỏ hơn, dùng cho Drive / Streamlit).

    Compile lại với optimizer mới chưa chạy bước nào nên optimizer chưa có biến để lưu.
    """
    compile_model(model, 1e-5)
    model.save(path)
    return path


def load_trained(path):
    """Load file .keras đã train (ChannelPool đã được đăng ký khi import file này).

    compile=False: chỉ cần để dự đoán / Grad-CAM / copy weight, không cần optimizer.
    Nếu Keras đang cài cũ hơn bản đã lưu file (vd Keras 3.12 đọc file lưu bằng 3.13) thì
    không đọc được config; khi đó dựng lại kiến trúc theo tên file (vd step4_seed0.keras)
    rồi nạp trọng số từ file .keras.
    """
    try:
        return keras.models.load_model(path, compile=False)
    except (TypeError, ValueError):
        name = os.path.basename(path).split("_seed")[0]
        if name.startswith("step"):
            model, _ = build_step(int(name[4:]), weights=None)
        elif name in ("effb0", "effb0_frozen", "effb0_cbam"):
            model, _ = build_effnet(use_cbam=name == "effb0_cbam", weights=None)
        else:
            raise
        model.load_weights(path)
        return model
