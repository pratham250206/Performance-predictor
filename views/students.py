"""Page 2: Student Management with searchable table, pagination, and student profile view."""

import math
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    pill_html,
    priority_tone,
    render_demo_notice,
    render_empty_state,
    render_kpi_card,
    render_section_header,
    risk_tone,
)
from components.charts import plot_single_student_trend
from components.layout import navigate_to
from config.settings import RISK_CLASSES, RISK_EXPLANATIONS
from services.data_service import apply_cohort_filters, get_student_rule_indicators
from utils.recommendations import RecommendationEngine

PAGE_SIZE = 20


def _render_student_profile(row: pd.Series) -> None:
    """Render a clean, privacy-conscious student profile view."""
    risk = str(row["Risk_Level"])
    tone = risk_tone(risk)

    header_col, btn_col = st.columns([3, 1], vertical_alignment="center")
    with header_col:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.75rem; flex-wrap:wrap;">
                <h3 style="margin:0;">{row['Student_Name']}</h3>
                {pill_html(str(row['Student_ID']), 'neutral')}
                {pill_html(risk, tone)}
            </div>
            <div style="font-size:0.86rem; color:var(--ep-text-muted); margin-top:0.25rem;">
                {row['Department']} · {row['Class_Name']} · {row['Section']} · {row['Academic_Year']} ({row['Term']})
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("Open in Assessment Form", key=f"prof_assess_{row['Student_ID']}", width="stretch"):
            # Pre-fill Individual Assessment form with this student's values (does NOT auto-predict)
            st.session_state["prefill_assessment"] = {
                "student_id": str(row["Student_ID"]),
                "name": str(row["Student_Name"]),
                "age": int(row["Age"]),
                "gender": str(row["Gender"]),
                "parent_edu": str(row["Parental_Education"]),
                "ses": str(row["Socioeconomic_Status"]),
                "attendance": float(round(row["Attendance_Rate"], 1)),
                "midterm": float(round(row["Past_Midterm_Score"], 1)),
                "quiz": float(round(row["Quiz_Average"], 1)),
                "study_hours": float(round(row["Study_Hours_Per_Week"], 1)),
                "lms_logins": int(row["LMS_Logins"]),
                "forum_posts": int(row["Forum_Posts"]),
                "resource_access": int(row["Resource_Access_Frequency"]),
                "delay": float(round(row["Assignment_Submission_Delay"], 1)),
                "w_hours": [float(round(row[f"W{i}_Study_Hours"], 1)) for i in range(1, 13)],
                "w_logins": [float(round(row[f"W{i}_LMS_Logins"], 1)) for i in range(1, 13)],
            }
            st.session_state.pop("last_assessment_result", None)
            navigate_to("assessment")
            st.rerun()

    st.caption(RISK_EXPLANATIONS.get(risk, ""))

    # Key metrics (sensitive demographic attributes intentionally omitted from teacher-facing profile)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Attendance", f"{row['Attendance_Rate']:.1f}%", "Target: 80%+", "green" if row["Attendance_Rate"] >= 80 else "red" if row["Attendance_Rate"] < 65 else "amber")
    with m2:
        render_kpi_card("Midterm", f"{row['Past_Midterm_Score']:.1f}", "Out of 100", "blue")
    with m3:
        render_kpi_card("Quiz Avg", f"{row['Quiz_Average']:.1f}", "Out of 100", "blue")
    with m4:
        render_kpi_card("Study Hours", f"{row['Study_Hours_Per_Week']:.1f}h", "Per week", "green" if row["Study_Hours_Per_Week"] >= 10 else "amber")
    with m5:
        render_kpi_card("LMS Logins", f"{int(row['LMS_Logins'])}", f"{int(row['Forum_Posts'])} forum posts", "neutral")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.4, 1])
    with left:
        with st.container(border=True):
            w_hours = [float(row[f"W{i}_Study_Hours"]) for i in range(1, 13)]
            w_logins = [float(row[f"W{i}_LMS_Logins"]) for i in range(1, 13)]
            st.plotly_chart(
                plot_single_student_trend(w_hours, w_logins, title="12-Week Study Hours & LMS Engagement"),
                width="stretch",
            )
            st.caption(
                f"Activity trend slope: {row['Activity_Slope']:+.2f} hrs/week · "
                f"Study consistency: {row['Consistency_Index'] * 100:.0f}% · "
                f"Avg assignment delay: {row['Assignment_Submission_Delay']:+.1f} days · "
                f"Resource accesses: {int(row['Resource_Access_Frequency'])}"
            )
    with right:
        with st.container(border=True):
            st.markdown("**Key Risk & Support Factors**")
            st.caption("Plain-language indicators derived from this student's current snapshot.")
            for ind in get_student_rule_indicators(row):
                ind_tone = "red" if ind["severity"] == "high" else "amber" if ind["severity"] == "medium" else "green"
                st.markdown(
                    f"<div style='margin-bottom:0.55rem;'>{pill_html(ind['label'], ind_tone)} "
                    f"<div style='font-size:0.83rem; color:var(--ep-text-secondary); margin-top:0.2rem;'>{ind['detail']}</div></div>",
                    unsafe_allow_html=True,
                )

    # Automated Recommendations (clearly separated from teacher-logged actions)
    recs = RecommendationEngine().generate_interventions(row.to_dict())
    with st.container(border=True):
        st.markdown("**Recommended Next Steps (Automated Suggestions)**")
        st.caption("Generated by EduPredict's rule-based Recommendation Engine. Teacher review is required before taking action.")
        rc_cols = st.columns(len(recs["interventions"]))
        for col, item in zip(rc_cols, recs["interventions"]):
            with col:
                st.markdown(
                    f"<div style='border:1px solid var(--ep-border); border-radius:10px; padding:0.85rem; height:100%;'>"
                    f"<div style='margin-bottom:0.35rem;'>{pill_html(item['priority'] + ' Priority', priority_tone(item['priority']))}</div>"
                    f"<div style='font-weight:600; font-size:0.9rem; color:var(--ep-text); margin-bottom:0.3rem;'>{item['title']}</div>"
                    f"<div style='font-size:0.82rem; color:var(--ep-text-secondary); margin-bottom:0.4rem;'>{item['action']}</div>"
                    f"<div style='font-size:0.75rem; color:var(--ep-text-muted);'>Follow-up: {item['timeline']}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with st.expander("Assessment History & Privacy Note"):
        st.caption(
            f"Latest snapshot date: **{row['Last_Assessment_Date']}**. "
            "Historical multi-term assessment logs are not yet available in this demo dataset (single snapshot per student). "
            "Sensitive background attributes used internally by the research model are hidden from standard roster views."
        )


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_demo_notice("Sensitive demographic fields are intentionally omitted from teacher-facing directory tables.")

    # Search & Filter Controls
    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns([2, 1.1, 1.1, 1.1])
        with r1c1:
            search = st.text_input("Search students", placeholder="Search by Student ID, name, class, or department...", key="stu_search")
        with r1c2:
            depts = ["All Departments"] + sorted(df["Department"].unique().tolist())
            dept = st.selectbox("Department", depts, key="stu_dept")
        with r1c3:
            class_pool = df if dept == "All Departments" else df[df["Department"] == dept]
            classes = ["All Classes"] + sorted(class_pool["Class_Name"].unique().tolist())
            cls = st.selectbox("Class", classes, key="stu_class")
        with r1c4:
            risk_filter = st.multiselect("Category", RISK_CLASSES, default=RISK_CLASSES, key="stu_risk")

        r2c1, r2c2, r2c3 = st.columns([1.2, 1.2, 1])
        with r2c1:
            sections = ["All Sections"] + sorted(df["Section"].unique().tolist())
            sec = st.selectbox("Section", sections, key="stu_section")
        with r2c2:
            sort_map = {
                "Risk Priority (At Risk first)": ("Risk_Priority", True),
                "Academic Score (Low to High)": ("Academic_Score", True),
                "Academic Score (High to Low)": ("Academic_Score", False),
                "Attendance (Low to High)": ("Attendance_Rate", True),
                "Name (A–Z)": ("Student_Name", True),
                "Last Assessed (Newest)": ("Last_Assessment_Date", False),
            }
            sort_label = st.selectbox("Sort by", list(sort_map.keys()), key="stu_sort")
        with r2c3:
            att_range = st.slider("Attendance %", 0, 100, (0, 100), key="stu_att_range")

    fdf = apply_cohort_filters(
        df,
        academic_year=st.session_state.get("global_academic_year", "All Years"),
        department=dept,
        class_name=cls,
        section=sec,
        risk_levels=risk_filter,
        attendance_range=att_range,
        search_query=search,
    )

    if fdf.empty:
        render_empty_state(
            "No matching students found",
            "Adjust your search query, category filter, or attendance range to view student records.",
        )
        return

    sort_col, sort_asc = sort_map[sort_label]
    fdf = fdf.sort_values(by=sort_col, ascending=sort_asc).reset_index(drop=True)

    # Pagination
    total_pages = max(1, math.ceil(len(fdf) / PAGE_SIZE))
    st.session_state.setdefault("stu_page_num", 1)
    if st.session_state["stu_page_num"] > total_pages:
        st.session_state["stu_page_num"] = 1

    pg_info, pg_ctrl = st.columns([3, 1.4], vertical_alignment="center")
    with pg_info:
        render_section_header(
            f"Student Directory ({len(fdf):,} matching)",
            "Showing page {} of {} ({} students per page). Select a student below to open their profile.".format(
                st.session_state["stu_page_num"], total_pages, PAGE_SIZE
            ),
        )
    with pg_ctrl:
        st.session_state["stu_page_num"] = int(
            st.number_input("Page", min_value=1, max_value=total_pages, value=st.session_state["stu_page_num"], step=1, key="stu_page_input")
        )

    start = (st.session_state["stu_page_num"] - 1) * PAGE_SIZE
    page_df = fdf.iloc[start : start + PAGE_SIZE].copy()
    page_df["Risk Indicator"] = page_df["Risk_Level"].map(
        {"At Risk": "High Attention", "Average Performer": "Monitor", "High Performer": "On Track"}
    )

    display_cols = [
        "Student_ID", "Student_Name", "Class_Name", "Section",
        "Attendance_Rate", "Academic_Score", "Risk_Level", "Risk Indicator", "Last_Assessment_Date",
    ]
    st.dataframe(
        page_df[display_cols].rename(
            columns={
                "Student_ID": "Student ID",
                "Student_Name": "Student Name",
                "Class_Name": "Class",
                "Attendance_Rate": "Attendance %",
                "Academic_Score": "Academic Score",
                "Risk_Level": "Category",
                "Last_Assessment_Date": "Last Assessment",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
            "Academic Score": st.column_config.NumberColumn(format="%.1f / 100"),
        },
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    render_section_header("Student Profile View", "Select any student from the filtered list to inspect detailed academic indicators and 12-week trends.")

    options = fdf["Student_ID"].tolist()
    label_map = {r["Student_ID"]: f"{r['Student_ID']} — {r['Student_Name']} ({r['Class_Name']}, {r['Risk_Level']})" for _, r in fdf.iterrows()}
    default_id = st.session_state.get("selected_student_id")
    default_idx = options.index(default_id) if default_id in options else 0

    selected_id = st.selectbox(
        "Select Student Profile",
        options,
        index=default_idx,
        format_func=lambda sid: label_map[sid],
        key="stu_profile_select",
    )
    st.session_state["selected_student_id"] = selected_id
    selected_row = fdf[fdf["Student_ID"] == selected_id].iloc[0]

    with st.container(border=True):
        _render_student_profile(selected_row)
