"""Build Plotly charts for the dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

METRICS = ["precision", "recall", "f1", "roc_auc", "pr_auc"]

PALETTE = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "red": "#e34948",
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "muted": "#898781",
    "gridline": "#e1e0d9",
    "baseline": "#c3c2b7",
}

# Blue/red keeps fraud and legit distinct for color vision deficiencies.
CLASS_COLOR_MAP = {"Fraud": PALETTE["red"], "Legit": PALETTE["blue"]}

_axis_style = dict(gridcolor=PALETTE["gridline"], zerolinecolor=PALETTE["baseline"], linecolor=PALETTE["muted"])

pio.templates["fraud_theme"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=PALETTE["ink"], size=13),
        title=dict(font=dict(size=16)),
        colorway=[PALETTE["blue"], PALETTE["orange"]],
        xaxis=_axis_style,
        yaxis=_axis_style,
        margin=dict(t=50, l=60, r=30, b=40),
    )
)
pio.templates.default = "fraud_theme"


def comparison_bar_figure(results_df, run_a, run_b):
    """Compare two runs across metrics."""
    row_a = results_df[results_df["run"] == run_a].iloc[0]
    row_b = results_df[results_df["run"] == run_b].iloc[0]

    fig = go.Figure()
    fig.add_bar(name=run_a, x=METRICS, y=[row_a[m] for m in METRICS], marker_color=PALETTE["blue"])
    fig.add_bar(name=run_b, x=METRICS, y=[-row_b[m] for m in METRICS], marker_color=PALETTE["orange"])
    fig.update_layout(
        barmode="relative",
        title=f"{run_a}  vs  {run_b}",
        yaxis_title="metric value",
        yaxis_tickformat=".2f",
    )
    return fig


def fraud_by_hour_figure(fraud_by_hour: dict):
    """Plot the precomputed hourly fraud counts."""
    hours = sorted(int(h) for h in fraud_by_hour)
    counts = pd.Series([fraud_by_hour[str(h)] for h in hours], index=hours)
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        labels={"x": "Hour of day", "y": "Fraud count"},
        title="Fraud count by hour of day",
    )
    fig.update_traces(marker_color=PALETTE["blue"])
    return fig


def embedding_scatter_figure(cache, method):
    """Keep points in one trace so clicks map to cache rows."""
    point_colors = np.where(cache["y"] == 1, CLASS_COLOR_MAP["Fraud"], CLASS_COLOR_MAP["Legit"])
    labels = np.where(cache["y"] == 1, "Fraud", "Legit")

    fig = go.Figure(
        go.Scatter(
            x=cache["coords"][:, 0],
            y=cache["coords"][:, 1],
            mode="markers",
            marker=dict(color=point_colors, opacity=0.6, size=7),
            text=labels,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )
    for class_name in ["Legit", "Fraud"]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(color=CLASS_COLOR_MAP[class_name], size=9),
                name=class_name,
            )
        )
    fig.update_layout(title=f"{method.upper()} projection of transactions", xaxis_title="x", yaxis_title="y")
    return fig


def feature_importance_figure(shap_cache, chart_type="bar"):
    importance = np.abs(shap_cache["shap_values"]).mean(axis=0)
    imp_df = pd.DataFrame(
        {"feature": shap_cache["feature_names"], "importance": importance}
    ).sort_values("importance", ascending=True)

    if chart_type == "treemap":
        # Set color here so the treemap uses the numeric colorscale.
        fig = px.treemap(
            imp_df,
            path=["feature"],
            values="importance",
            color="importance",
            color_continuous_scale=[[0, PALETTE["surface"]], [1, PALETTE["blue"]]],
            title="Feature importance",
        )
        return fig

    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        title="Feature importance (mean |SHAP value|)",
    )
    fig.update_traces(marker_color=PALETTE["blue"])
    return fig


def shap_waterfall_figure(shap_cache, row_idx=0, top_n=15):
    """Show feature contributions toward fraud or legit."""
    values = shap_cache["shap_values"][row_idx]
    feature_names = shap_cache["feature_names"]
    order = np.argsort(np.abs(values))[::-1][:top_n]

    fig = go.Figure(
        go.Bar(
            x=values[order],
            y=[feature_names[i] for i in order],
            orientation="h",
            marker_color=[PALETTE["red"] if v > 0 else PALETTE["blue"] for v in values[order]],
        )
    )
    fig.update_layout(
        title=f"SHAP contributions toward fraud (base value = {shap_cache['base_value']:.3f})",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def threshold_curve_figure(y_true, y_scores, threshold, curve_type="pr"):
    """Mark the chosen threshold on the ROC or PR curve."""
    y_pred = (y_scores >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    recall_point = tp / (tp + fn) if (tp + fn) else 0.0
    precision_point = tp / (tp + fp) if (tp + fp) else 1.0
    fpr_point = fp / (fp + tn) if (fp + tn) else 0.0

    if curve_type == "roc":
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc_val = roc_auc_score(y_true, y_scores)

        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=PALETTE["blue"]), name="ROC curve")
        fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines", line=dict(color=PALETTE["muted"], dash="dot"), name="No-skill"
        )
        fig.add_scatter(
            x=[fpr_point],
            y=[recall_point],
            mode="markers",
            marker=dict(color=PALETTE["red"], size=12, line=dict(color=PALETTE["surface"], width=2)),
            name=f"threshold = {threshold:.2f}",
        )
        fig.update_layout(
            title=f"ROC curve (AUC = {auc_val:.3f})",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1],
        )
        return fig

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    auc_val = average_precision_score(y_true, y_scores)
    no_skill = float(np.mean(y_true))

    fig = go.Figure()
    fig.add_scatter(x=recall, y=precision, mode="lines", line=dict(color=PALETTE["blue"]), name="PR curve")
    fig.add_hline(y=no_skill, line_dash="dot", line_color=PALETTE["muted"], annotation_text="no-skill baseline")
    fig.add_scatter(
        x=[recall_point],
        y=[precision_point],
        mode="markers",
        marker=dict(color=PALETTE["red"], size=12, line=dict(color=PALETTE["surface"], width=2)),
        name=f"threshold = {threshold:.2f}",
    )
    fig.update_layout(
        title=f"Precision-Recall curve (PR-AUC = {auc_val:.3f})",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.02],
    )
    return fig


def confusion_matrix_figure(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Pred: Legit", "Pred: Fraud"],
        y=["True: Legit", "True: Fraud"],
        color_continuous_scale=[[0, PALETTE["surface"]], [1, PALETTE["blue"]]],
        title="Confusion matrix",
    )
    return fig
