"""Trang Explainability: Grad-CAM so với mask chuyên gia (RQ2) – số liệu và gallery."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (CLASS_NAMES, FIGURES, ORDER, PALETTE, RESULTS, label, load_runs, no_results,
                   page_setup)

page_setup("Explainability")
st.markdown("""
Grad-CAM maps are compared with the expert tumour masks of the **860 tumour images** in the BRISC test set:
- **IoU<sub>CAM</sub>** – overlap between the map thresholded at 0.5 and the mask
- **Hit (Pointing Game)** – whether the hottest pixel falls inside the tumour
- **Energy** – share of the map's total activation that lies inside the mask
""", unsafe_allow_html=True)

runs = [r for r in load_runs() if "gradcam" in r]
if not runs:
    no_results("Grad-CAM results (notebook 03)")
    st.stop()

score = st.radio("Score", ["iou", "hit", "energy"], horizontal=True,
                 format_func={"iou": "IoU_CAM", "hit": "Pointing Game hit rate", "energy": "Energy"}.get)

rows = []
for r in runs:
    g = r["gradcam"]
    rows.append({"model": r["model"], "seed": r["seed"], "group": "all", "value": g["all"][score]})
    for k in ("small", "medium", "large"):
        if k in g["by_size"]:
            rows.append({"model": r["model"], "seed": r["seed"], "group": k, "value": g["by_size"][k][score]})
d = pd.DataFrame(rows).groupby(["model", "group"], as_index=False)["value"].mean()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Overall")
    a = d[d.group == "all"].copy()
    a["label"] = a.model.map(label)
    fig = px.bar(a, x="label", y="value", color="model", color_discrete_map=PALETTE,
                 category_orders={"model": ORDER}, text_auto=".3f")
    fig.update_layout(height=380, showlegend=False, xaxis_title="", yaxis_title=score)
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("By tumour size")
    s = d[d.group != "all"]
    fig = px.line(s, x="group", y="value", color="model", markers=True, color_discrete_map=PALETTE,
                  category_orders={"group": ["small", "medium", "large"], "model": ORDER})
    fig.update_layout(height=380, xaxis_title="tumour size (tertiles of mask area)", yaxis_title=score)
    st.plotly_chart(fig, width="stretch")

st.subheader("Per-image scores")
avail = sorted({(r["model"], r["seed"]) for r in runs}, key=lambda t: (ORDER.index(t[0]), t[1]))
pick = st.selectbox("Run", avail, format_func=lambda t: f"{label(t[0])} · seed {t[1]}")
f = RESULTS / f"gradcam_{pick[0]}_seed{pick[1]}.csv"
if f.exists():
    g = pd.read_csv(f)
    g["correct"] = g.pred == g.label
    fig = px.box(g, x="label", y=score if score != "hit" else "iou", color="correct",
                 points="outliers", category_orders={"label": ["glioma", "meningioma", "pituitary"]},
                 labels={"label": "class"})
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{len(g)} images · correct predictions: {g.correct.mean():.1%}")

st.subheader("Gallery: MRI · mask · Grad-CAM step 2 · Grad-CAM step 4")
grids = sorted(FIGURES.glob("gradcam_grid_seed*.png"))
if grids:
    for p in grids:
        st.image(str(p), caption=p.stem.replace("_", " ") + " – red titles mark wrong predictions",
                 width="stretch")
else:
    no_results("Grad-CAM grid figure")
