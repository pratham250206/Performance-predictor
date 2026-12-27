"""Reusable Plotly chart builders styled consistently for EduPredict Light/Dark themes."""

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from components.theme import get_risk_color_map, get_theme_tokens, style_plotly_fig
from config.settings import FEATURE_LABELS, RISK_CLASSES


def plot_risk_distribution(df: pd.DataFrame, title: str = "Student Category Distribution") -> go.Figure:
    colors = get_risk_color_map()
    counts = df["Risk_Level"].value_counts().reindex(RISK_CLASSES, fill_value=0).reset_index()
    counts.columns = ["Category", "Count"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["Category"],
                values=counts["Count"],
                hole=0.58,
                marker=dict(colors=[colors[c] for c in counts["Category"]]),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Students: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    style_plotly_fig(fig, title=title, height=320)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        margin=dict(l=16, r=16, t=44, b=40),
    )
    return fig


def plot_performance_histogram(df: pd.DataFrame, column: str = "Academic_Score", title: str = "Performance Distribution") -> go.Figure:
    colors = get_risk_color_map()
    fig = px.histogram(
        df,
        x=column,
        color="Risk_Level",
        nbins=24,
        category_orders={"Risk_Level": RISK_CLASSES},
        color_discrete_map=colors,
        barmode="overlay",
        opacity=0.72,
    )
    style_plotly_fig(fig, title=title, height=320)
    fig.update_layout(
        xaxis_title=FEATURE_LABELS.get(column, column.replace("_", " ")),
        yaxis_title="Students",
        legend_title_text="",
    )
    return fig


def plot_weekly_trend_lines(
    grouped_df: pd.DataFrame,
    title: str,
    y_label: str,
    height: int = 310,
) -> go.Figure:
    colors = get_risk_color_map()
    fig = go.Figure()
    for col in RISK_CLASSES:
        if col in grouped_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=grouped_df.index,
                    y=grouped_df[col],
                    mode="lines+markers",
                    name=col,
                    line=dict(color=colors[col], width=2.5),
                    marker=dict(size=6, color=colors[col]),
                    hovertemplate=f"<b>{col}</b><br>%{{x}}: %{{y:.1f}}<extra></extra>",
                )
            )
    style_plotly_fig(fig, title=title, height=height)
    fig.update_layout(xaxis_title="Week", yaxis_title=y_label)
    return fig


def plot_single_student_trend(
    weekly_hours: List[float],
    weekly_logins: Optional[List[float]] = None,
    title: str = "12-Week Learning Activity",
    height: int = 280,
) -> go.Figure:
    t = get_theme_tokens()
    weeks = [f"W{i}" for i in range(1, 13)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weeks,
            y=weekly_hours,
            mode="lines+markers",
            name="Study Hours",
            line=dict(color=t["primary"], width=2.5),
            marker=dict(size=7, color=t["primary"]),
            hovertemplate="<b>%{x}</b><br>Study Hours: %{y:.1f} hrs<extra></extra>",
        )
    )
    if weekly_logins is not None:
        fig.add_trace(
            go.Scatter(
                x=weeks,
                y=weekly_logins,
                mode="lines+markers",
                name="LMS Logins",
                yaxis="y2",
                line=dict(color=t["secondary_blue"], width=2, dash="dot"),
                marker=dict(size=6, color=t["secondary_blue"]),
                hovertemplate="<b>%{x}</b><br>LMS Logins: %{y:.1f}<extra></extra>",
            )
        )
    style_plotly_fig(fig, title=title, height=height)
    fig.update_layout(
        xaxis_title="Week",
        yaxis_title="Study Hours",
        yaxis2=dict(
            title="LMS Logins",
            overlaying="y",
            side="right",
            showgrid=False,
            tickfont=dict(color=t["text_secondary"], size=11),
            title_font=dict(color=t["text_secondary"], size=12),
        ) if weekly_logins is not None else None,
        margin=dict(l=44, r=44 if weekly_logins is not None else 20, t=44, b=36),
    )
    return fig


def plot_group_comparison(df: pd.DataFrame, group_col: str, metric_col: str = "Academic_Score", title: str = "Class Comparison") -> go.Figure:
    t = get_theme_tokens()
    agg = df.groupby(group_col).agg(
        value=(metric_col, "mean"),
        students=("Student_ID", "count"),
        at_risk=("Risk_Level", lambda s: (s == "At Risk").sum()),
    ).reset_index().sort_values("value", ascending=True)

    fig = go.Figure(
        go.Bar(
            y=agg[group_col],
            x=agg["value"],
            orientation="h",
            marker=dict(color=t["primary"]),
            text=[f"{v:.1f}" for v in agg["value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Average: %{x:.1f}<br>Students: %{customdata[0]}<br>At Risk: %{customdata[1]}<extra></extra>",
            customdata=np.stack([agg["students"], agg["at_risk"]], axis=1),
        )
    )
    style_plotly_fig(fig, title=title, height=max(270, 50 * len(agg) + 90))
    fig.update_layout(
        xaxis_title=FEATURE_LABELS.get(metric_col, metric_col.replace("_", " ")),
        yaxis_title="",
        margin=dict(l=140, r=44, t=44, b=36),
    )
    return fig


def plot_attendance_vs_score(df: pd.DataFrame, title: str = "Attendance vs Academic Score") -> go.Figure:
    colors = get_risk_color_map()
    sample = df if len(df) <= 500 else df.sample(500, random_state=42)
    fig = px.scatter(
        sample,
        x="Attendance_Rate",
        y="Academic_Score",
        color="Risk_Level",
        category_orders={"Risk_Level": RISK_CLASSES},
        color_discrete_map=colors,
        hover_data=["Student_ID", "Student_Name", "Class_Name", "Section"],
        opacity=0.72,
    )
    style_plotly_fig(fig, title=title, height=340)
    fig.update_layout(
        xaxis_title="Attendance Rate (%)",
        yaxis_title="Academic Score (Avg of Midterm & Quiz)",
        legend_title_text="",
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, columns: List[str], title: str = "Feature Correlation Matrix") -> go.Figure:
    t = get_theme_tokens()
    labels = [FEATURE_LABELS.get(c, c.replace("_", " ")) for c in columns]
    corr = df[columns].corr().to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr,
            x=labels,
            y=labels,
            colorscale=[[0.0, t["red"]], [0.5, t["surface_alt"]], [1.0, t["primary"]]],
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr, 2),
            texttemplate="%{text}",
            textfont=dict(size=10, color=t["text"]),
            hovertemplate="%{y} vs %{x}: <b>%{z:.2f}</b><extra></extra>",
        )
    )
    style_plotly_fig(fig, title=title, height=460)
    fig.update_layout(
        margin=dict(l=140, r=20, t=44, b=110),
        xaxis=dict(tickangle=-35, tickfont=dict(size=10, color=t["text_secondary"])),
        yaxis=dict(tickfont=dict(size=10, color=t["text_secondary"])),
    )
    return fig


def plot_confusion_matrix(cm, title: str = "Confusion Matrix", labels: Optional[List[str]] = None) -> go.Figure:
    t = get_theme_tokens()
    labels = labels or RISK_CLASSES
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0.0, t["surface_alt"]], [0.45, t["secondary_blue"]], [1.0, t["primary"]]],
            text=z,
            texttemplate="%{text}",
            textfont=dict(size=13),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    style_plotly_fig(fig, title=title, height=320)
    fig.update_layout(
        xaxis_title="Predicted Category",
        yaxis_title="Actual Category",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=120, r=20, t=44, b=50),
    )
    return fig


def plot_training_curves(history: dict, title: str = "Training & Validation Loss") -> go.Figure:
    t = get_theme_tokens()
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig = go.Figure()
    if "train_loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["train_loss"],
                mode="lines",
                name="Training Loss",
                line=dict(color=t["primary"], width=2.2),
            )
        )
    if "val_loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["val_loss"],
                mode="lines",
                name="Validation Loss",
                line=dict(color=t["amber"], width=2.2, dash="dash"),
            )
        )
    style_plotly_fig(fig, title=title, height=300)
    fig.update_layout(xaxis_title="Epoch", yaxis_title="Cross-Entropy Loss")
    return fig


def plot_model_leaderboard(leaderboard_df: pd.DataFrame, metric: str = "F1-score") -> go.Figure:
    t = get_theme_tokens()
    df_sorted = leaderboard_df.sort_values(metric, ascending=True)
    fig = go.Figure(
        go.Bar(
            y=df_sorted["Model Name"],
            x=df_sorted[metric] * 100,
            orientation="h",
            marker=dict(color=t["primary"]),
            text=[f"{v * 100:.1f}%" for v in df_sorted[metric]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>" + metric + ": %{x:.2f}%<extra></extra>",
        )
    )
    style_plotly_fig(fig, title=f"Model Comparison by {metric}", height=max(300, 40 * len(df_sorted) + 80))
    fig.update_layout(
        xaxis=dict(range=[0, 108], title=f"{metric} (%)"),
        yaxis_title="",
        margin=dict(l=190, r=44, t=44, b=36),
    )
    return fig


def restyle_xai_figure(fig: go.Figure, title: Optional[str] = None, height: int = 360) -> go.Figure:
    """Restyle SHAP/LIME figures emitted by models/explainers.py to match our active SaaS theme."""
    t = get_theme_tokens()
    for trace in fig.data:
        if getattr(trace, "type", "") == "bar" and hasattr(trace, "marker"):
            mc = getattr(trace.marker, "color", None)
            if isinstance(mc, (list, tuple)):
                new_colors = [t["red"] if c == "#ef4444" else t["green"] if c == "#10b981" else t["primary"] for c in mc]
                trace.marker.color = new_colors
                trace.marker.line = dict(width=0)
            else:
                trace.marker.color = t["primary"]
                trace.marker.colorscale = None
                trace.marker.line = dict(width=0)
    style_plotly_fig(fig, title=title or (fig.layout.title.text if fig.layout.title else None), height=height)
    fig.update_layout(margin=dict(l=210, r=24, t=46, b=40))
    return fig
