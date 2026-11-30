"""Grad-CAM và 3 điểm đo vị trí so với mask chuyên gia: IoU_CAM, Hit (Pointing Game), Energy."""
import cv2
import keras
import numpy as np
import tensorflow as tf

# Layer lấy Grad-CAM cho từng model (CLAUDE.md)
GRADCAM_LAYERS = {
    "step0": "conv4",              # Conv2D cuối của CNN
    "step1": "conv5_block3_out",
    "step2": "conv5_block3_out",
    "step3": "cbam_ca_out",
    "step4": "cbam_out",
    "effb0": "top_activation",
    "effb0_cbam": "cbam_out",
}


def make_grad_model(model, layer_name):
    """Model phụ trả về (feature map của layer_name, xác suất dự đoán)."""
    return keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])


def grad_cam_batch(grad_model, imgs, class_idx=None):
    """Grad-CAM cho một batch ảnh (N, 224, 224, 3), dải 0-255.

    class_idx=None -> dùng lớp model dự đoán. Có thể truyền mảng nhãn thật (N,).
    Trả về (cam (N, h, w) chuẩn hoá về [0, 1], lớp đã dùng (N,), xác suất (N, 4)).
    """
    imgs = tf.convert_to_tensor(imgs, tf.float32)
    with tf.GradientTape() as tape:
        fmap, pred = grad_model(imgs, training=False)
        idx = tf.argmax(pred, axis=1) if class_idx is None else tf.constant(class_idx)
        score = tf.gather(pred, idx, axis=1, batch_dims=1)    # xác suất của lớp đã chọn
    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2))              # alpha_k = trung bình gradient
    cam = tf.nn.relu(tf.einsum("nhwk,nk->nhw", fmap, weights)).numpy()
    cam = cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-8)
    return cam, np.asarray(idx), pred.numpy()


def grad_cam(model, img, layer_name, class_idx=None):
    """Grad-CAM cho 1 ảnh (224, 224, 3). Trả về (cam [0, 1], lớp đã dùng)."""
    ids = None if class_idx is None else [class_idx]
    cam, idx, _ = grad_cam_batch(make_grad_model(model, layer_name), img[None, ...], ids)
    return cam[0], int(idx[0])


def cam_scores(cam, mask, thr=0.5):
    """So Grad-CAM với mask (kích thước gốc, 0-255). Trả về (IoU_CAM, Hit, Energy)."""
    cam = cv2.resize(cam.astype(np.float32), (mask.shape[1], mask.shape[0]))
    m = mask > 127
    b = cam >= thr
    iou = (b & m).sum() / max((b | m).sum(), 1)
    y, x = np.unravel_index(cam.argmax(), cam.shape)
    hit = bool(m[y, x])                                       # điểm nóng nhất có nằm trong u?
    energy = cam[m].sum() / max(cam.sum(), 1e-8)              # tỉ lệ "năng lượng" rơi vào u
    return float(iou), hit, float(energy)


def overlay(img, cam, alpha=0.4):
    """Chồng Grad-CAM (bảng màu JET) lên ảnh để vẽ hình / hiển thị trên Streamlit. Trả về uint8 RGB."""
    img = np.clip(img, 0, 255).astype(np.uint8)
    heat = cv2.resize(cam.astype(np.float32), (img.shape[1], img.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img + alpha * heat)
