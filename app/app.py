"""Trang chủ Streamlit. Chạy: streamlit run app/app.py"""
import streamlit as st

from utils import LADDER, MODEL_INFO, available_models, load_json, load_runs, page_setup, runs_table

page_setup("Explainable Brain Tumor MRI Classification")

st.markdown("""
**From Scratch to Attention** – a step-wise study of brain tumour MRI classification
(glioma, meningioma, pituitary, no tumour) on **BRISC 2025**, where Grad-CAM explanations are
scored against expert tumour masks.
""")

runs = runs_table(load_runs())
audit = load_json("data_audit_summary.json")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fixed test set", f"{audit['brisc_test']:,} images" if audit else "1,000 images")
c2.metric("Trained runs", len(runs))
c3.metric("Models available", len(available_models()))
if not runs.empty and (runs.model == "step4").any():
    c4.metric("Step 4 accuracy (mean)", f"{runs[runs.model == 'step4'].accuracy.mean():.2%}")
else:
    c4.metric("Step 4 accuracy", "–")

st.subheader("The ladder: one change per step")
st.table({"Step": [MODEL_INFO[m][0] for m in LADDER], "Change": [MODEL_INFO[m][1] for m in LADDER]})

st.subheader("Research questions")
st.markdown("""
- **RQ1** – How much does transfer learning help compared with training from scratch?
- **RQ2** – Does CBAM make Grad-CAM land on the tumour? (IoU<sub>CAM</sub>, Pointing Game, Energy)
- **RQ3** – Does the model hold on an external test set with near-duplicates removed?
""", unsafe_allow_html=True)

st.subheader("Pages")
st.markdown("""
- **Diagnose** – upload an MRI slice or pick a test sample; see class probabilities and the Grad-CAM overlay.
- **Compare Models** – interactive charts across all steps and models.
- **Explainability** – Grad-CAM against expert masks, by tumour size and plane.
- **About Data** – dataset, splits and the near-duplicate audit.
""")
