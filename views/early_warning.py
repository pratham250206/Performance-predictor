"""Page 5: Early Warning System (decision-support indicators only; never labels students as dropouts)."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    render_banner,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from components.charts import plot_risk_distribution, plot_weekly_trend_lines
from components.layout import navigate_to
from config.settings import RISK_CLASSES
from services.data_service import apply_cohort_filters, compute_weekly_trends


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_banner(
        "Predictions and warning indicators are decision-support tools to help educators offer timely academic support — "
        "not final judgments or dropout labels about any student.",
        tone="amber",
        title="Responsible Use Notice",
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            classes = ["All Classes"] + sorted(df["Class_Name"].unique().tolist())
            cls = st.selectbox("Class", classes, key="ew_class")
        with c2:
            sections = ["All Sections"] + sorted(df["Section"].unique().tolist())
            sec = st.selectbox("Section", sections, key="ew_section")
        with c3:
            risk_sel = st.multiselect("Risk Category", RISK_CLASSES, default=RISK_CLASSES, key="ew_risk")
        with c4:
            att_range = st.slider("Attendance Range (%)", 0, 100, (0, 100), key="ew_att")

    fdf = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        class_name=cls,
        section=sec,
        risk_levels=risk_sel,
        attendance_range=att_range,
    )

    if fdf.empty:
        render_empty_state("No students match these early-warning filters", "Broaden the attendance range or select additional categories.")
        return

    at_risk_df = fdf[fdf["Risk_Level"] == "At Risk"]
    avg_df = fdf[fdf["Risk_Level"] == "Average Performer"]
    high_df = fdf[fdf["Risk_Level"] == "High Performer"]
    declining_df = fdf[fdf["Is_Declining_Activity"]]
    low_att_df = fdf[fdf["Attendance_Rate"] < 75.0]
    delayed_df = fdf[fdf["Assignment_Submission_Delay"] > 1.5]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("At Risk", f"{len(at_risk_df)}", "Priority follow-up", tone="red")
    with k2:
        render_kpi_card("Average Performer", f"{len(avg_df)}", "Steady baseline", tone="amber")
    with k3:
        render_kpi_card("High Performer", f"{len(high_df)}", "Strong progress", tone="green")
    with k4:
        render_kpi_card("Declining Activity", f"{len(declining_df)}", "Slope < −0.15 hrs/wk", tone="amber")
    with k5:
        render_kpi_card("Late Submissions", f"{len(delayed_df)}", "Avg delay > 1.5 days", tone="red")

    ch1, ch2 = st.columns([1, 1.35])
    with ch1:
        with st.container(border=True):
            st.plotly_chart(plot_risk_distribution(fdf, "Risk Distribution"), width="stretch")
    with ch2:
        with st.container(border=True):
            hours_g, _ = compute_weekly_trends(fdf)
            st.plotly_chart(
                plot_weekly_trend_lines(hours_g, "12-Week Study Momentum by Category", "Avg Study Hours"),
                width="stretch",
            )

    render_section_header("Actionable Indicator Queues", "Filter students by specific warning signals to coordinate outreach.")
    tabs = st.tabs([
        f"At Risk ({len(at_risk_df)})",
        f"Declining Activity ({len(declining_df)})",
        f"Low Attendance <75% ({len(low_att_df)})",
        f"Delayed Assignments ({len(delayed_df)})",
    ])

    def _show_queue(sub_df: pd.DataFrame, sort_col: str, ascending: bool, explanation: str, key_suffix: str) -> None:
        st.caption(explanation)
        if sub_df.empty:
            render_empty_state("No students flagged in this queue", "All students matching your active filters are outside this threshold.")
            return
        ordered = sub_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
        st.dataframe(
            ordered[["Student_ID", "Student_Name", "Class_Name", "Section", "Attendance_Rate", "Academic_Score", "Assignment_Submission_Delay", "Activity_Slope", "Risk_Level"]].rename(
                columns={
                    "Student_ID": "Student ID",
                    "Student_Name": "Student Name",
                    "Class_Name": "Class",
                    "Attendance_Rate": "Attendance %",
                    "Academic_Score": "Score",
                    "Assignment_Submission_Delay": "Avg Delay (d)",
                    "Activity_Slope": "Weekly Trend",
                    "Risk_Level": "Category",
                }
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
                "Score": st.column_config.NumberColumn(format="%.1f"),
                "Avg Delay (d)": st.column_config.NumberColumn(format="%+.1f"),
                "Weekly Trend": st.column_config.NumberColumn(format="%+.2f hrs/wk"),
            },
        )
        c_sel, c_btn = st.columns([2.5, 1], vertical_alignment="bottom")
        with c_sel:
            pick = st.selectbox(
                "Inspect student profile",
                ordered["Student_ID"].tolist(),
                format_func=lambda sid: f"{sid} — {ordered.loc[ordered['Student_ID']==sid, 'Student_Name'].values[0]}",
                key=f"ew_pick_{key_suffix}",
            )
        with c_btn:
            if st.button("Open Profile", key=f"ew_open_{key_suffix}", width="stretch"):
                st.session_state["selected_student_id"] = pick
                navigate_to("students")
                st.rerun()

    with tabs[0]:
        _show_queue(
            at_risk_df, "Risk_Indication_Index", False,
            "Students classified as At Risk based on combined attendance, score, and submission indicators. Consider scheduling a supportive check-in.",
            "at_risk",
        )
    with tabs[1]:
        _show_queue(
            declining_df, "Activity_Slope", True,
            "Students whose 12-week study hours are trending downward (more than 0.15 hrs/week decline). Early check-ins can reverse disengagement.",
            "declining",
        )
    with tabs[2]:
        _show_queue(
            low_att_df, "Attendance_Rate", True,
            "Students with attendance below 75%. Attendance barriers may be academic, scheduling-related, or personal — approach with empathy.",
            "low_att",
        )
    with tabs[3]:
        _show_queue(
            delayed_df, "Assignment_Submission_Delay", False,
            "Students averaging more than 1.5 days late on assignments. Task scaffolding and milestone reminders often help.",
            "delayed",
        )
