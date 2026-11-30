"""Trang Diagnose: upload ảnh hoặc chọn ảnh mẫu -> xác suất 4 lớp + Grad-CAM (+ IoU nếu có mask)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils import (CLASS_NAMES, CLASSES, SAMPLES, available_models, label, load_model,
                   load_samples, page_setup, prepare_image)

page_setup("Diagnose")

models = available_models()
if not models:
    st.warning("No trained model found in `models/`. Download the `.keras` files from Google Drive "
               "into `models/` (see README).")
    st.stop()

from src.gradcam import GRADCAM_LAYERS, cam_scores, grad_cam, overlay

left, right = st.columns([1, 2])
with left:
    default = list(models).index("step4") if "step4" in models else 0
    name = st.selectbox("Model", list(models), index=default, format_func=label)
    source = st.radio("Image", ["Test sample (with mask)", "Upload"], horizontal=True)
    mask = None
    if source == "Upload":
        up = st.file_uploader("MRI slice (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is None:
            st.info("Upload a brain MRI slice to run the model.")
            st.stop()
        x, orig = prepare_image(up)
        true_label = None
    else:
        samples = load_samples()
        if samples is None:
            st.warning("No samples in `app/samples/`.")
            st.stop()
        opt = st.selectbox("Sample", samples.index,
                           format_func=lambda i: f"{samples.file[i]} · {CLASS_NAMES[samples.label[i]]}"
                                                 f" · {samples.plane[i]} · {samples.tumor_size[i] or '-'}")
        row = samples.loc[opt]
        x, orig = prepare_image(SAMPLES / row.file)
        true_label = row.label
        if isinstance(row.mask, str):
            from PIL import Image
            mask = np.array(Image.open(SAMPLES / row.mask).convert("L"))
    use_true = st.checkbox("Explain the true class instead of the predicted one",
                           value=False, disabled=true_label is None)

model = load_model(models[name])
prob = model(x[None], training=False).numpy()[0]
pred = int(prob.argmax())
cls_idx = CLASSES.index(true_label) if (use_true and true_label) else None
cam, used = grad_cam(model, x, GRADCAM_LAYERS[name], cls_idx)

with right:
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction", CLASS_NAMES[CLASSES[pred]])
    m2.metric("Confidence", f"{prob[pred]:.1%}")
    if true_label:
        m3.metric("Ground truth", CLASS_NAMES[true_label],
                  "correct" if CLASSES[pred] == true_label else "wrong",
                  delta_color="normal" if CLASSES[pred] == true_label else "inverse")
    fig = go.Figure(go.Bar(x=prob, y=[CLASS_NAMES[c] for c in CLASSES], orientation="h",
                           marker_color=["#d9534f" if i == pred else "#7ba3cc" for i in range(4)],
                           text=[f"{p:.1%}" for p in prob], textposition="auto"))
    fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(range=[0, 1],
                      tickformat=".0%"), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")

cols = st.columns(3 if mask is not None else 2)
cols[0].image(orig, caption="Input MRI", width="stretch")
cols[1].image(overlay(x, cam), caption=f"Grad-CAM for '{CLASS_NAMES[CLASSES[used]]}' "
                                        f"(layer {GRADCAM_LAYERS[name]})", width="stretch")
if mask is not None:
    iou, hit, energy = cam_scores(cam, mask)
    cols[2].image(mask, caption="Expert mask", width="stretch")
    a, b, c = st.columns(3)
    a.metric("IoU (CAM ≥ 0.5 vs mask)", f"{iou:.3f}")
    b.metric("Pointing Game hit", "yes" if hit else "no")
    c.metric("Energy inside mask", f"{energy:.1%}")
st.caption("Grad-CAM shows which regions raised the score of the explained class. "
           "Red = high, blue = low. It is an explanation of the model, not a segmentation.")
