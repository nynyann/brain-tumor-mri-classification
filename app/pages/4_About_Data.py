"""Trang About Data: bộ dữ liệu, split, kết quả audit ảnh gần trùng."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import CLASS_NAMES, CLASSES, SAMPLES, load_csv, load_json, load_samples, page_setup

page_setup("About Data")
st.markdown("""
- **BRISC 2025** ([Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025),
  [paper](https://arxiv.org/abs/2506.14318)) – 6,000 contrast-enhanced T1-weighted MRI slices,
  official split 5,000 train / 1,000 test, expert masks for the tumour images.
  Used for training, validation and the **fixed test set**.
- **Brain Tumor MRI Dataset** by Nickparvar
  ([Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)) –
  only its `Testing/` folder, as an **external test set**, after removing near-duplicates of BRISC training images.
""")

splits = load_csv("brisc_splits.csv")
if splits is not None:
    st.subheader("Class distribution (BRISC 2025)")
    cnt = splits.groupby(["label", "split"]).size().reset_index(name="images")
    cnt["class"] = cnt.label.map(CLASS_NAMES)
    fig = px.bar(cnt, x="class", y="images", color="split", barmode="group", text="images",
                 category_orders={"split": ["train", "val", "test"],
                                  "class": [CLASS_NAMES[c] for c in CLASSES]})
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    st.caption("Validation = 1/6 of the official training split (StratifiedGroupKFold, seed 42); "
               "near-duplicate groups stay on one side.")

    c1, c2 = st.columns(2)
    test = splits[splits.split == "test"]
    with c1:
        st.markdown("**Test images by imaging plane**")
        pl = test.groupby(["plane", "label"]).size().unstack(fill_value=0)
        pl.index = [{"ax": "axial", "co": "coronal", "sa": "sagittal"}.get(p, p) for p in pl.index]
        st.dataframe(pl.rename(columns=CLASS_NAMES), width="stretch")
    with c2:
        st.markdown("**Test tumour images by size (tertiles of mask area)**")
        sz = test.dropna(subset=["tumor_size"]).groupby(["tumor_size", "label"]).size().unstack(fill_value=0)
        st.dataframe(sz.reindex(["small", "medium", "large"]).rename(columns=CLASS_NAMES),
                     width="stretch")

audit = load_json("data_audit_summary.json")
if audit:
    st.subheader("Near-duplicate audit (perceptual hash, Hamming distance ≤ "
                 f"{audit['phash_threshold']})")
    a, b, c = st.columns(3)
    a.metric("BRISC test with a near-duplicate in BRISC train",
             f"{audit['brisc_test_near_dup_in_train']} / {audit['brisc_test']}",
             f"{audit['brisc_test_near_dup_in_train'] / audit['brisc_test']:.1%}", delta_color="off")
    b.metric("Nickparvar test overlapping BRISC train (removed)",
             f"{audit['nick_test_overlap_brisc_train']} / {audit['nick_test_total']}",
             f"{audit['nick_test_overlap_brisc_train'] / audit['nick_test_total']:.1%}", delta_color="off")
    c.metric("Clean external test set", f"{audit['nick_cross_test_clean']:,} images")

samples = load_samples()
if samples is not None:
    st.subheader("Example test images")
    cols = st.columns(4)
    for i, (_, r) in enumerate(samples[samples.label.isin(CLASSES)].groupby("label").head(1).iterrows()):
        cols[i % 4].image(str(SAMPLES / r.file), caption=f"{CLASS_NAMES[r.label]} · {r.plane}",
                          width="stretch")
