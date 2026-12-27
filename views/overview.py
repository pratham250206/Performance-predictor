"""Page 1: Overview Dashboard."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    render_demo_notice,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from components.charts import (
    plot_group_comparison,
    plot_performance_histogram,
    plot_risk_distribution,
    plot_weekly_trend_lines,
)
from components.layout import navigate_to
from config.settings import DEFAULT_TERMS
from services.data_service import apply_cohort_filters, compute_weekly_trends


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_demo_notice(
        f"Model status: {model_status['status_label']}."
        if model_status["ml_ready"]
        else "Prediction models are not initialized yet — dashboard summaries reflect the cached synthetic cohort."
    )

    # Filter bar
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            term = st.selectbox("Semester / Term", DEFAULT_TERMS, key="ov_term")
        with f2:
            depts = ["All Departments"] + sorted(df["Department"].unique().tolist())
            dept = st.selectbox("Department", depts, key="ov_dept")
        with f3:
            class_pool = df if dept == "All Departments" else df[df["Department"] == dept]
            classes = ["All Classes"] + sorted(class_pool["Class_Name"].unique().tolist())
            cls = st.selectbox("Class", classes, key="ov_class")
        with f4:
            sections = ["All Sections"] + sorted(df["Section"].unique().tolist())
            sec = st.selectbox("Section", sections, key="ov_section")

    fdf = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        term=term,
        department=dept,
        class_name=cls,
        section=sec,
    )

    if fdf.empty:
        render_empty_state(
            "No student records match these filters",
            "Try clearing one or more filters (Department, Class, Section, or Academic Session) to view institutional metrics.",
        )
        return

    total = len(fdf)
    at_risk = int((fdf["Risk_Level"] == "At Risk").sum())
    high_perf = int((fdf["Risk_Level"] == "High Performer").sum())
    avg_att = float(fdf["Attendance_Rate"].mean())
    avg_score = float(fdf["Academic_Score"].mean())
    assessed = int(fdf["Last_Assessment_Date"].notna().sum())

    # 6 clean, uncluttered KPI cards in 2 balanced rows (or 3+3 for tablet readability)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Students", f"{total:,}", "Active demo cohort records", tone="blue")
    with k2:
        render_kpi_card("Students Assessed", f"{assessed:,}", f"{assessed / total * 100:.0f}% with recent snapshot", tone="blue")
    with k3:
        render_kpi_card("Requiring Attention", f"{at_risk:,}", f"{at_risk / total * 100:.1f}% classified as At Risk", tone="red")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card("Average Attendance", f"{avg_att:.1f}%", "Target guideline: 80%+", tone="green" if avg_att >= 80 else "amber")
    with k5:
        render_kpi_card("Average Performance", f"{avg_score:.1f}/100", "Mean of midterm & quiz scores", tone="green" if avg_score >= 70 else "amber")
    with k6:
        render_kpi_card("High Performers", f"{high_perf:,}", f"{high_perf / total * 100:.1f}% of selected cohort", tone="green")

    # Quick Actions
    render_section_header("Quick Actions", "Jump straight into your most common workflows.")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("Assess One Student", key="ov_qa_assess", type="primary", width="stretch"):
            navigate_to("assessment")
            st.rerun()
    with qa2:
        if st.button("Review Early Warnings", key="ov_qa_ew", width="stretch"):
            navigate_to("early_warning")
            st.rerun()
    with qa3:
        if st.button("Upload Class CSV", key="ov_qa_bulk", width="stretch"):
            navigate_to("bulk_assessment")
            st.rerun()
    with qa4:
        if st.button("Open Analytics & Reports", key="ov_qa_reports", width="stretch"):
            navigate_to("analytics_reports")
            st.rerun()

    # Row 1 Charts: Distribution
    render_section_header("Performance & Risk Overview")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_risk_distribution(fdf, "Student Category Distribution"), width="stretch")
    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_performance_histogram(fdf, "Academic_Score", "Academic Score Distribution"), width="stretch")

    # Row 2 Charts: Weekly Trends & Class Comparison
    hours_grouped, logins_grouped = compute_weekly_trends(fdf)
    t1, t2 = st.columns(2)
    with t1:
        with st.container(border=True):
            st.plotly_chart(
                plot_weekly_trend_lines(hours_grouped, "Weekly Study Hours (12-Week Average)", "Avg Hours / Week"),
                width="stretch",
            )
    with t2:
        with st.container(border=True):
            group_col = "Section" if cls != "All Classes" else "Class_Name"
            label = "Section" if group_col == "Section" else "Class"
            st.plotly_chart(
                plot_group_comparison(fdf, group_col, "Academic_Score", f"{label}-Wise Average Score"),
                width="stretch",
            )

    # Tables: Recent Assessments & Students Requiring Attention
    b1, b2 = st.columns(2)
    with b1:
        with st.container(border=True):
            st.markdown("**Students Requiring Attention**")
            st.caption("Top 8 students in the current filter ordered by composite risk indicator.")
            att_df = (
                fdf[fdf["Risk_Level"] == "At Risk"]
                .sort_values("Risk_Indication_Index", ascending=False)
                .head(8)[["Student_ID", "Student_Name", "Class_Name", "Attendance_Rate", "Academic_Score"]]
            )
            if att_df.empty:
                st.info("No students are classified as At Risk in this selection.")
            else:
                st.dataframe(
                    att_df.rename(
                        columns={
                            "Student_ID": "ID",
                            "Student_Name": "Student",
                            "Class_Name": "Class",
                            "Attendance_Rate": "Attendance %",
                            "Academic_Score": "Score",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
                        "Score": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
    with b2:
        with st.container(border=True):
            st.markdown("**Recent Assessments (Demo Snapshots)**")
            st.caption("Latest 8 student records ordered by assessment date.")
            recent_df = (
                fdf.sort_values("Last_Assessment_Date", ascending=False)
                .head(8)[["Last_Assessment_Date", "Student_ID", "Student_Name", "Academic_Score", "Risk_Level"]]
            )
            st.dataframe(
                recent_df.rename(
                    columns={
                        "Last_Assessment_Date": "Date",
                        "Student_ID": "ID",
                        "Student_Name": "Student",
                        "Academic_Score": "Score",
                        "Risk_Level": "Category",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={"Score": st.column_config.NumberColumn(format="%.1f")},
            )
