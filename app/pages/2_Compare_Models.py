"""Trang Compare Models: biểu đồ Plotly so sánh các bậc và model trên BRISC test."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (CLASS_NAMES, CLASSES, ORDER, PALETTE, label, load_runs, no_results, page_setup,
                   runs_table)

page_setup("Compare Models")
runs = load_runs()
df = runs_table(runs)
if df.empty:
    no_results("training results")
    st.stop()

st.caption("All numbers are on the fixed BRISC 2025 official test set (1,000 images). "
           "Bars show the mean over seeds; error bars show the standard deviation.")

metric = st.radio("Metric", ["accuracy", "macro_f1", "roc_auc", "iou_cam", "cross_macro_f1"],
                  horizontal=True,
                  format_func={"accuracy": "Accuracy", "macro_f1": "Macro-F1", "roc_auc": "ROC-AUC",
                               "iou_cam": "IoU_CAM (Grad-CAM vs mask)",
                               "cross_macro_f1": "Macro-F1 on external test"}.get)
agg = (df.dropna(subset=[metric]).groupby("model")[metric]
       .agg(["mean", "std", "count"]).reindex([m for m in ORDER if m in set(df.model)]).dropna(subset=["mean"]))
if agg.empty:
    no_results(f"values for {metric}")
else:
    fig = go.Figure(go.Bar(x=[label(m) for m in agg.index], y=agg["mean"],
                           error_y=dict(type="data", array=agg["std"].fillna(0)),
                           marker_color=[PALETTE[m] for m in agg.index],
                           text=[f"{v:.3f}<br>n={int(n)}" for v, n in zip(agg["mean"], agg["count"])],
                           textposition="outside"))
    lo = max(0, agg["mean"].min() - 0.1)
    fig.update_layout(height=420, yaxis=dict(range=[lo, min(1.02, agg["mean"].max() + 0.06)]),
                      margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")

st.subheader("Summary table")
show = df.groupby("model").agg(seeds=("seed", "count"), accuracy=("accuracy", "mean"),
                               macro_f1=("macro_f1", "mean"), roc_auc=("roc_auc", "mean"),
                               iou_cam=("iou_cam", "mean"), params_M=("params", "first"),
                               gflops=("gflops", "first"), fps=("fps", "first"))
show = show.reindex([m for m in ORDER if m in show.index])
show["params_M"] = show["params_M"] / 1e6
show.index = [label(m) for m in show.index]
st.dataframe(show.style.format(precision=4, na_rep="–"), width="stretch")

st.subheader("Per-class recall")
pc = []
for r in runs:
    for c in CLASSES:
        pc.append({"model": r["model"], "class": CLASS_NAMES[c],
                   "recall": r["test"]["per_class"][c]["recall"],
                   "f1": r["test"]["per_class"][c]["f1"]})
pc = pd.DataFrame(pc).groupby(["model", "class"], as_index=False).mean(numeric_only=True)
pc["model_label"] = pc.model.map(label)
fig = px.bar(pc, x="class", y="recall", color="model", barmode="group",
             color_discrete_map=PALETTE, category_orders={"model": ORDER},
             hover_data={"f1": ":.3f", "recall": ":.3f"})
fig.update_layout(height=380, yaxis=dict(range=[0, 1.02]), legend_title="")
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Confusion matrix")
    pick = st.selectbox("Run", range(len(runs)),
                        format_func=lambda i: f"{label(runs[i]['model'])} · seed {runs[i]['seed']}")
    cm = np.array(runs[pick]["test"]["confusion_matrix"])
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig = px.imshow(pct, x=[CLASS_NAMES[c] for c in CLASSES], y=[CLASS_NAMES[c] for c in CLASSES],
                    color_continuous_scale="Blues", zmin=0, zmax=1,
                    labels=dict(x="Predicted", y="True", color="row %"))
    fig.update_traces(text=cm, texttemplate="%{text}<br>%{z:.0%}")
    fig.update_layout(height=400, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("Learning curves")
    h = runs[pick].get("history", {})
    if h:
        ep = list(range(1, len(h["loss"]) + 1))
        k = st.radio("Curve", ["loss", "accuracy"], horizontal=True)
        fig = go.Figure([go.Scatter(x=ep, y=h[k], name="train", mode="lines+markers"),
                         go.Scatter(x=ep, y=h[f"val_{k}"], name="val", mode="lines+markers")])
        fig.update_layout(height=360, xaxis_title="epoch", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

st.subheader("Accuracy vs. speed")
eff = df.dropna(subset=["fps"]).groupby("model").agg(accuracy=("accuracy", "mean"), fps=("fps", "first"),
                                                     params=("params", "first"), device=("device", "first"))
if eff.empty:
    no_results("efficiency measurements (notebook 03)")
else:
    eff = eff.reset_index()
    eff["label"] = eff.model.map(label)
    fig = px.scatter(eff, x="fps", y="accuracy", size="params", color="model", text="label",
                     color_discrete_map=PALETTE, size_max=40, hover_data={"params": ":,"})
    fig.update_traces(textposition="top center")
    fig.update_layout(height=420, showlegend=False, xaxis_title="FPS (batch 1)")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Measured on: {', '.join(eff.device.dropna().unique())}. Batch size 1, without image loading.")
