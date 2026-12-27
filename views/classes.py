"""Page 4: Classes and Sections monitoring & comparison."""

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import (
    render_demo_notice,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from components.charts import (
    plot_performance_histogram,
    plot_risk_distribution,
    style_plotly_fig,
)
from components.layout import navigate_to
from components.theme import get_theme_tokens
from services.data_service import apply_cohort_filters


def _plot_section_weekly_compare(df: pd.DataFrame) -> go.Figure:
    t = get_theme_tokens()
    w_cols = [f"W{i}_Study_Hours" for i in range(1, 13)]
    palette = [t["primary"], t["green"], t["amber"], t["red"]]
    fig = go.Figure()
    for i, sec in enumerate(sorted(df["Section"].unique())):
        vals = df[df["Section"] == sec][w_cols].mean().values
        fig.add_trace(
            go.Scatter(
                x=[f"W{w}" for w in range(1, 13)],
                y=vals,
                mode="lines+markers",
                name=sec,
                line=dict(color=palette[i % len(palette)], width=2.4),
            )
        )
    style_plotly_fig(fig, title="Section Comparison: Weekly Study Hours", height=300)
    fig.update_layout(xaxis_title="Week", yaxis_title="Avg Study Hours")
    return fig


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_demo_notice(
        "Class and section groupings are derived from the synthetic demo cohort. "
        "Creating or editing persistent classes requires a connected database backend (not included in this UI phase)."
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            depts = ["All Departments"] + sorted(df["Department"].unique().tolist())
            dept = st.selectbox("Department", depts, key="cls_dept")
        with c2:
            class_pool = df if dept == "All Departments" else df[df["Department"] == dept]
            classes = sorted(class_pool["Class_Name"].unique().tolist())
            selected_class = st.selectbox("Select Class", classes, key="cls_name")
        with c3:
            sections = ["All Sections"] + sorted(df["Section"].unique().tolist())
            sec = st.selectbox("Section", sections, key="cls_section")

    fdf = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        department=dept,
        class_name=selected_class,
        section=sec,
    )

    if fdf.empty:
        render_empty_state("No records for this class selection", "Choose another academic session or section filter.")
        return

    # KPIs
    total = len(fdf)
    at_risk = int((fdf["Risk_Level"] == "At Risk").sum())
    declining = int(fdf["Is_Declining_Activity"].sum())
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Class Enrollment", f"{total}", selected_class, tone="blue")
    with k2:
        render_kpi_card("Class Avg Score", f"{fdf['Academic_Score'].mean():.1f}/100", "Midterm + quiz average", tone="green" if fdf["Academic_Score"].mean() >= 70 else "amber")
    with k3:
        render_kpi_card("Avg Attendance", f"{fdf['Attendance_Rate'].mean():.1f}%", "Target: 80%+", tone="green" if fdf["Attendance_Rate"].mean() >= 80 else "amber")
    with k4:
        render_kpi_card("Requiring Attention", f"{at_risk}", f"{declining} with declining trend", tone="red" if at_risk > 0 else "green")

    # Section Comparison Table (always compare sections of selected class)
    class_all_sections = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        department=dept,
        class_name=selected_class,
    )
    render_section_header("Section Comparison", f"Side-by-side metrics across sections in {selected_class}.")
    sec_summary = class_all_sections.groupby("Section").agg(
        Students=("Student_ID", "count"),
        Avg_Score=("Academic_Score", "mean"),
        Avg_Attendance=("Attendance_Rate", "mean"),
        Avg_Study_Hours=("Study_Hours_Per_Week", "mean"),
        At_Risk=("Risk_Level", lambda s: int((s == "At Risk").sum())),
        High_Performers=("Risk_Level", lambda s: int((s == "High Performer").sum())),
    ).reset_index()
    st.dataframe(
        sec_summary.rename(
            columns={
                "Avg_Score": "Avg Score",
                "Avg_Attendance": "Avg Attendance %",
                "Avg_Study_Hours": "Avg Study Hrs/Wk",
                "At_Risk": "At Risk",
                "High_Performers": "High Performers",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Avg Score": st.column_config.NumberColumn(format="%.1f"),
            "Avg Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
            "Avg Study Hrs/Wk": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        with st.container(border=True):
            st.plotly_chart(plot_risk_distribution(fdf, "Category Breakdown"), width="stretch")
    with ch2:
        with st.container(border=True):
            st.plotly_chart(plot_performance_histogram(fdf, "Academic_Score", "Score Distribution"), width="stretch")
    with ch3:
        with st.container(border=True):
            st.plotly_chart(_plot_section_weekly_compare(class_all_sections), width="stretch")

    # Roster table + open profile action
    render_section_header("Class Student Roster", "Sorted with students needing support listed first.")
    roster = fdf.sort_values(["Risk_Priority", "Risk_Indication_Index"], ascending=[True, False]).copy()
    st.dataframe(
        roster[["Student_ID", "Student_Name", "Section", "Attendance_Rate", "Academic_Score", "Study_Hours_Per_Week", "Assignment_Submission_Delay", "Risk_Level"]].rename(
            columns={
                "Student_ID": "Student ID",
                "Student_Name": "Name",
                "Attendance_Rate": "Attendance %",
                "Academic_Score": "Score",
                "Study_Hours_Per_Week": "Study Hrs/Wk",
                "Assignment_Submission_Delay": "Avg Delay (d)",
                "Risk_Level": "Category",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
            "Score": st.column_config.NumberColumn(format="%.1f"),
            "Study Hrs/Wk": st.column_config.NumberColumn(format="%.1f"),
            "Avg Delay (d)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )

    jc1, jc2 = st.columns([2.5, 1], vertical_alignment="bottom")
    with jc1:
        sids = roster["Student_ID"].tolist()
        slabels = {r["Student_ID"]: f"{r['Student_ID']} — {r['Student_Name']} ({r['Risk_Level']})" for _, r in roster.iterrows()}
        pick = st.selectbox("Open Student Profile", sids, format_func=lambda x: slabels[x], key="cls_pick_student")
    with jc2:
        if st.button("View Profile", key="cls_open_profile", type="primary", width="stretch"):
            st.session_state["selected_student_id"] = pick
            navigate_to("students")
            st.rerun()
