"""Page 8: Recommendations and Interventions."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    pill_html,
    priority_tone,
    render_banner,
    render_empty_state,
    render_section_header,
    risk_tone,
)
from config.settings import RISK_CLASSES
from services.data_service import apply_cohort_filters, get_student_rule_indicators
from utils.recommendations import RecommendationEngine


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    render_banner(
        "Automated recommendations are suggestions generated from student risk factors — they are NOT completed interventions. "
        "Teacher-recorded follow-ups require persistent database storage (not yet connected).",
        tone="blue",
        title="Recommendations vs Completed Interventions",
    )

    tabs = st.tabs(["Automated Recommendations", "Teacher-Recorded Interventions"])

    with tabs[0]:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                classes = ["All Classes"] + sorted(df["Class_Name"].unique().tolist())
                cls = st.selectbox("Class", classes, key="rec_class")
            with c2:
                risk_sel = st.multiselect("Category", RISK_CLASSES, default=["At Risk", "Average Performer"], key="rec_risk")
            with c3:
                limit = st.slider("Students shown", 5, 30, 12, step=1, key="rec_limit")

        fdf = apply_cohort_filters(
            df,
            academic_year=st.session_state.get("global_academic_year", "All Years"),
            class_name=cls,
            risk_levels=risk_sel,
        )

        if fdf.empty:
            render_empty_state("No students match your filters", "Select at least one category or broaden the class filter.")
            return

        ordered = fdf.sort_values(["Risk_Priority", "Risk_Indication_Index"], ascending=[True, False]).head(limit)
        engine = RecommendationEngine()

        render_section_header(
            f"Suggested Plans ({len(ordered)} of {len(fdf)} students)",
            "Ordered by risk priority. Each card lists supporting indicators, suggested action, and follow-up timeline.",
        )

        for idx, (_, row) in enumerate(ordered.iterrows()):
            recs = engine.generate_interventions(row.to_dict())
            indicators = get_student_rule_indicators(row)
            header = f"{row['Student_ID']} — {row['Student_Name']}  |  {row['Class_Name']} ({row['Section']})  |  {row['Risk_Level']}"
            with st.expander(header, expanded=(row["Risk_Level"] == "At Risk" and idx < 2)):
                st.markdown(
                    f"{pill_html(str(row['Risk_Level']), risk_tone(str(row['Risk_Level'])))} "
                    f"&nbsp; **Attendance:** {row['Attendance_Rate']:.1f}% &nbsp;·&nbsp; "
                    f"**Score:** {row['Academic_Score']:.1f}/100 &nbsp;·&nbsp; "
                    f"**Avg Delay:** {row['Assignment_Submission_Delay']:+.1f} d",
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
                st.markdown("**Supporting Risk Factors:** " + ", ".join(ind["label"] for ind in indicators))

                cols = st.columns(len(recs["interventions"]))
                for col, item in zip(cols, recs["interventions"]):
                    with col:
                        st.markdown(
                            f"<div style='border:1px solid var(--accent-border); border-left:3px solid var(--accent-primary); border-radius:10px; padding:0.9rem; height:100%; background:var(--surface-secondary);'>"
                            f"<div style='margin-bottom:0.3rem;'>{pill_html(item['priority'] + ' Priority', priority_tone(item['priority']))}</div>"
                            f"<div style='font-weight:600; font-size:0.88rem; color:var(--ep-text); margin-bottom:0.25rem;'>{item['title']}</div>"
                            f"<div style='font-size:0.81rem; color:var(--ep-text-secondary); margin-bottom:0.35rem;'>{item['action']}</div>"
                            f"<div style='font-size:0.74rem; color:var(--ep-text-muted);'>Timeline: {item['timeline']}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

    with tabs[1]:
        render_empty_state(
            "No teacher-recorded interventions logged yet",
            "EduPredict does not invent completed interventions. To record outreach notes, advisor assignments, and follow-up outcomes persistently, connect a database backend in a future phase.",
        )
