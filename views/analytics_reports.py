"""Page 7: Analytics and Reports."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import render_demo_notice, render_empty_state, render_section_header
from components.charts import (
    plot_attendance_vs_score,
    plot_correlation_heatmap,
    plot_group_comparison,
    plot_performance_histogram,
    plot_risk_distribution,
    plot_weekly_trend_lines,
)
from config.settings import DEFAULT_INSTITUTION_NAME, DEFAULT_TERMS
from services.data_service import apply_cohort_filters, compute_weekly_trends
from services.report_service import (
    build_class_report_markdown,
    build_institution_summary_html,
    sanitize_csv_cells,
)


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_demo_notice("All analytics and downloadable reports are generated directly from the active filtered demo cohort.")

    with st.container(border=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            term = st.selectbox("Term", DEFAULT_TERMS, key="ar_term")
        with f2:
            depts = ["All Departments"] + sorted(df["Department"].unique().tolist())
            dept = st.selectbox("Department", depts, key="ar_dept")
        with f3:
            class_pool = df if dept == "All Departments" else df[df["Department"] == dept]
            classes = ["All Classes"] + sorted(class_pool["Class_Name"].unique().tolist())
            cls = st.selectbox("Class", classes, key="ar_class")

    fdf = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        term=term,
        department=dept,
        class_name=cls,
    )

    if fdf.empty:
        render_empty_state("No data matches the selected filters", "Broaden your department, class, or term filters to run analytics.")
        return

    tabs = st.tabs([
        "Attendance & Scores",
        "12-Week Learning Activity",
        "Class Comparisons",
        "Advanced Analytics",
        "Reports & Exports",
    ])

    with tabs[0]:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            with st.container(border=True):
                st.plotly_chart(plot_attendance_vs_score(fdf, "Attendance vs Academic Score"), width="stretch")
        with c2:
            with st.container(border=True):
                st.plotly_chart(plot_risk_distribution(fdf, "Category Distribution"), width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.plotly_chart(plot_performance_histogram(fdf, "Past_Midterm_Score", "Midterm Score Distribution"), width="stretch")
        with p2:
            with st.container(border=True):
                st.plotly_chart(plot_performance_histogram(fdf, "Quiz_Average", "Quiz Average Distribution"), width="stretch")

    with tabs[1]:
        hours_g, logins_g = compute_weekly_trends(fdf)
        with st.container(border=True):
            st.plotly_chart(
                plot_weekly_trend_lines(hours_g, "12-Week Mean Study Hours by Category", "Avg Study Hours / Week", height=340),
                width="stretch",
            )
        with st.container(border=True):
            st.plotly_chart(
                plot_weekly_trend_lines(logins_g, "12-Week Mean LMS Logins by Category", "Avg LMS Logins / Week", height=340),
                width="stretch",
            )

    with tabs[2]:
        metric_choice = st.selectbox(
            "Comparison Metric",
            ["Academic_Score", "Attendance_Rate", "Study_Hours_Per_Week", "LMS_Logins", "Quiz_Average", "Past_Midterm_Score"],
            format_func=lambda x: x.replace("_", " "),
            key="ar_comp_metric",
        )
        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.plotly_chart(plot_group_comparison(fdf, "Department", metric_choice, "By Department"), width="stretch")
        with g2:
            with st.container(border=True):
                st.plotly_chart(plot_group_comparison(fdf, "Class_Name", metric_choice, "By Class"), width="stretch")

    with tabs[3]:
        render_section_header(
            "Advanced Statistical Analysis",
            "Feature correlations and descriptive summary statistics for institutional analysts.",
        )
        corr_cols = [
            "Attendance_Rate", "Study_Hours_Per_Week", "Past_Midterm_Score", "Quiz_Average",
            "LMS_Logins", "Forum_Posts", "Assignment_Submission_Delay",
            "LMS_Efficiency_Score", "Consistency_Index", "Risk_Indication_Index",
        ]
        with st.container(border=True):
            st.plotly_chart(plot_correlation_heatmap(fdf, corr_cols, "Feature Correlation Matrix"), width="stretch")

        with st.expander("Descriptive Statistics Table"):
            st.dataframe(fdf[corr_cols].describe().round(2), width="stretch")

    with tabs[4]:
        render_section_header(
            "Downloadable Reports & Exports",
            "Export summaries for academic reviews, department meetings, or offline record-keeping.",
        )
        inst_name = st.session_state.get("institution_name", DEFAULT_INSTITUTION_NAME)
        filter_summary = f"Year={st.session_state.get('global_academic_year', 'All Years')}, Term={term}, Dept={dept}, Class={cls}"

        r1, r2, r3 = st.columns(3)
        with r1:
            with st.container(border=True):
                st.markdown("**Institution Summary Report**")
                st.caption("Print-ready HTML brief with overall KPIs and department breakdown (save as PDF via browser print).")
                html_doc = build_institution_summary_html(fdf, inst_name)
                st.download_button(
                    "Download HTML Report",
                    data=html_doc,
                    file_name="edupredict_institution_summary.html",
                    mime="text/html",
                    width="stretch",
                )
        with r2:
            with st.container(border=True):
                st.markdown("**Class Performance Report**")
                st.caption("Concise Markdown brief listing summary statistics and top students requiring follow-up.")
                md_doc = build_class_report_markdown(fdf, f"Performance Report — {cls}", filter_summary)
                st.download_button(
                    "Download Markdown Brief",
                    data=md_doc,
                    file_name="edupredict_class_report.md",
                    mime="text/markdown",
                    width="stretch",
                )
        with r3:
            with st.container(border=True):
                st.markdown("**Filtered Cohort CSV**")
                st.caption("Spreadsheet-safe CSV export containing teacher-facing columns (no sensitive background fields).")
                export_cols = [
                    "Student_ID", "Student_Name", "Department", "Class_Name", "Section",
                    "Academic_Year", "Term", "Attendance_Rate", "Past_Midterm_Score",
                    "Quiz_Average", "Academic_Score", "Study_Hours_Per_Week",
                    "LMS_Logins", "Assignment_Submission_Delay", "Risk_Level", "Last_Assessment_Date",
                ]
                safe_export = sanitize_csv_cells(fdf[export_cols])
                st.download_button(
                    "Download Cohort CSV",
                    data=safe_export.to_csv(index=False),
                    file_name="edupredict_cohort_export.csv",
                    mime="text/csv",
                    width="stretch",
                )

        st.caption("Need an individual student assessment brief? Run a student evaluation in **Individual Assessment** to generate printable HTML and Markdown student reports.")
