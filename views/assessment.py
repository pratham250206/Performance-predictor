"""Page 3: Individual Student Assessment (predict-on-click only; never auto-triggers on input change)."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    pill_html,
    priority_tone,
    render_banner,
    render_kpi_card,
    render_probability_bars,
    render_section_header,
    risk_tone,
)
from components.charts import plot_single_student_trend, restyle_xai_figure
from components.layout import render_model_init_panel
from config.settings import ASSESSMENT_TEMPLATES, FEATURE_LABELS, RISK_EXPLANATIONS
from services.data_service import get_education_levels
from services.model_service import load_model_bundle, predict_single_student
from services.report_service import build_student_html_report, build_student_markdown_report
from utils.db_logger import log_prediction_to_gsheets


def _get_defaults(template_name: str) -> Dict[str, Any]:
    prefill = st.session_state.get("prefill_assessment")
    if prefill and template_name == "Loaded from Student Profile":
        return prefill
    return ASSESSMENT_TEMPLATES.get(template_name, ASSESSMENT_TEMPLATES["Custom (Start from defaults)"])


def _render_result(res: Dict[str, Any], student_id: str, student_name: str) -> None:
    pred = res["predicted_class"]
    tone = risk_tone(pred)
    wm = res["weekly_metrics"]

    st.markdown("<hr>", unsafe_allow_html=True)
    render_section_header(
        "Assessment Result",
        "Predictions are decision-support indicators generated from historical patterns — never final judgments about a student.",
    )

    # Prominent plain-language banner
    banner_tone = "red" if tone == "red" else "amber" if tone == "amber" else "green"
    render_banner(
        f"{RISK_EXPLANATIONS[pred]}  |  Suggested priority: {res['priority_label']}.",
        tone=banner_tone,
        title=f"Predicted Category: {pred} ({student_name} · {student_id})",
    )

    # Top KPI row distinguishing model confidence from actual indicators
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Model Confidence",
            f"{res['confidence_pct']:.1f}%",
            "Predicted class probability (not a grade)",
            tone="blue",
        )
    with k2:
        att = float(res["student_data"]["Attendance_Rate"])
        render_kpi_card("Attendance", f"{att:.1f}%", "Actual input · target 80%+", "green" if att >= 80 else "red" if att < 65 else "amber")
    with k3:
        render_kpi_card("Engagement", wm["engagement_label"], f"Index {wm['engagement_score']:.0f}/100", "green" if wm["engagement_label"] == "High" else "amber" if wm["engagement_label"] == "Moderate" else "red")
    with k4:
        render_kpi_card("12-Week Trend", wm["trend_label"], f"Consistency {wm['consistency_score']:.0f}%", "green" if wm["trend_key"] == "improving" else "red" if wm["trend_key"] == "declining" else "amber")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.15])
    with c1:
        with st.container(border=True):
            st.markdown("**Predicted Class Probabilities**")
            st.caption(f"Primary model: {res['primary_model_name']}. Probabilities represent model certainty across categories, not student test scores.")
            render_probability_bars(res["probabilities"])
            if res.get("ml_predicted_class") and res.get("dl_predicted_class"):
                st.caption(
                    f"Model agreement check — Random Forest: **{res['ml_predicted_class']}** · "
                    f"Hybrid CNN-LSTM: **{res['dl_predicted_class']}**"
                )
    with c2:
        with st.container(border=True):
            st.markdown("**Why This Prediction?**")
            st.caption("Top factors highlighted by local explanation analysis (LIME, using Random Forest backbone).")
            exp_list = res.get("lime_exp_list") or []
            if exp_list:
                for rule, weight in exp_list[:5]:
                    direction = "Increases At Risk likelihood" if weight > 0 else "Protective (reduces risk likelihood)"
                    d_tone = "red" if weight > 0 else "green"
                    # Translate technical column name inside rule where possible
                    pretty_rule = rule
                    for k, v in FEATURE_LABELS.items():
                        pretty_rule = pretty_rule.replace(k, v)
                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; align-items:center; gap:0.5rem; padding:0.3rem 0; border-bottom:1px solid var(--ep-border);'>"
                        f"<span style='font-size:0.83rem; color:var(--ep-text);'>{pretty_rule}</span>"
                        f"{pill_html(direction.split(' (')[0], d_tone)}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Local explanation chart unavailable because the Random Forest explainer is not initialized.")

    # 12-week trend + optional advanced LIME chart
    with st.container(border=True):
        st.plotly_chart(
            plot_single_student_trend(res["weekly_hours"], res["weekly_logins"], title="12-Week Learning Activity Trend"),
            width="stretch",
        )

    if res.get("lime_fig") is not None:
        with st.expander("Advanced: Detailed Factor Contribution Chart (LIME)"):
            fig = restyle_xai_figure(res["lime_fig"], title="Local Factor Weights for 'At Risk' Class")
            st.plotly_chart(fig, width="stretch")
            st.caption("Positive (red) bars increase the model's estimated likelihood of 'At Risk'. Negative (green) bars reduce it.")

    # Personalized recommendations from existing RecommendationEngine
    recs = res["recommendations"]
    with st.container(border=True):
        st.markdown("**Recommended Next Steps (Automated Suggestions)**")
        st.caption(f"Suggested intervention priority: **{res['priority_label']}**. Automated suggestions should be reviewed by an educator.")
        cols = st.columns(len(recs["interventions"]))
        for col, item in zip(cols, recs["interventions"]):
            with col:
                st.markdown(
                    f"<div style='border:1px solid var(--ep-border); border-radius:10px; padding:0.85rem; height:100%;'>"
                    f"<div style='margin-bottom:0.35rem;'>{pill_html(item['priority'] + ' Priority', priority_tone(item['priority']))}</div>"
                    f"<div style='font-weight:600; font-size:0.9rem; color:var(--ep-text); margin-bottom:0.3rem;'>{item['title']}</div>"
                    f"<div style='font-size:0.82rem; color:var(--ep-text-secondary); margin-bottom:0.4rem;'>{item['action']}</div>"
                    f"<div style='font-size:0.75rem; color:var(--ep-text-muted);'>Follow-up timeline: {item['timeline']}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # Downloads & optional logging status
    render_section_header("Download Assessment Report")
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in student_id) or "student"
    html_report = build_student_html_report(
        student_id=student_id,
        features=res["engineered_dict"],
        prediction=pred,
        probabilities=res["probabilities"],
        explanation_list=res.get("lime_exp_list", []),
        recommendations=recs,
    )
    md_report = build_student_markdown_report(
        student_id=student_id,
        features=res["engineered_dict"],
        prediction=pred,
        probabilities=res["probabilities"],
        recommendations=recs,
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Printable HTML Report",
            data=html_report,
            file_name=f"{safe_id}_Academic_Assessment.html",
            mime="text/html",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download Markdown Summary",
            data=md_report,
            file_name=f"{safe_id}_Academic_Summary.md",
            mime="text/markdown",
            width="stretch",
        )

    if "last_gsheets_status" in st.session_state:
        ok, msg = st.session_state["last_gsheets_status"]
        if ok:
            st.success(f"Google Sheets log: {msg}")
        else:
            with st.expander("Optional Google Sheets Logging Status (Not Active)", expanded=False):
                st.caption(msg)


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    bundle = load_model_bundle()
    if not bundle["ml_ready"] and not bundle["dl_ready"]:
        render_model_init_panel(context_label="Individual Student Assessment", key_prefix="assess_init")
        return

    active_engine = (
        "Phase 3 Weighted Blend (ML+DL, Feature Set F, Calibrated) + LIME (Phase 3 XGBoost)"
        if bundle.get("phase3_ready")
        else "Hybrid CNN-LSTM + Random Forest (with LIME)"
        if bundle.get("dl_ready")
        else "Random Forest (with LIME)"
    )
    render_banner(
        f"Active engine: {active_engine}. "
        "Changes to inputs never trigger predictions automatically — click 'Predict Performance' when ready.",
        tone="blue",
    )

    template_options = list(ASSESSMENT_TEMPLATES.keys())
    if "prefill_assessment" in st.session_state:
        template_options = ["Loaded from Student Profile"] + template_options

    top_c1, top_c2 = st.columns([2.2, 1], vertical_alignment="bottom")
    with top_c1:
        selected_template = st.selectbox(
            "Profile Template (for quick testing)",
            template_options,
            key="assess_template_select",
            help="Load an example student profile or start from defaults.",
        )
    with top_c2:
        if st.button("Reset Form", key="assess_reset_btn", width="stretch"):
            st.session_state.pop("last_assessment_result", None)
            st.session_state.pop("last_gsheets_status", None)
            st.session_state.pop("prefill_assessment", None)
            st.session_state["assess_form_version"] = st.session_state.get("assess_form_version", 0) + 1
            st.rerun()

    defaults = _get_defaults(selected_template)
    edu_levels = get_education_levels()
    ver = st.session_state.get("assess_form_version", 0)
    t_key = f"{ver}_{selected_template}"

    # Input Form
    with st.container(border=True):
        st.markdown("#### Section A · Student Information")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            student_id = st.text_input("Student ID *", value=defaults["student_id"], key=f"id_{t_key}", help="Required unique identifier (e.g., STD-1001).")
        with a2:
            student_name = st.text_input("Student Name *", value=defaults["name"], key=f"name_{t_key}", help="Required display name for the report.")
        with a3:
            age = st.number_input("Age (years) *", min_value=15, max_value=60, value=int(defaults["age"]), step=1, key=f"age_{t_key}", help="Valid range: 15–60.")
        with a4:
            gender = st.selectbox("Gender *", ["Female", "Male"], index=0 if defaults["gender"] == "Female" else 1, key=f"gen_{t_key}", help="Required by the existing trained research model.")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("#### Section B · Academic Performance")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            attendance = st.number_input("Attendance Rate (%) *", min_value=0.0, max_value=100.0, value=float(defaults["attendance"]), step=1.0, key=f"att_{t_key}", help="Percentage of scheduled sessions attended (0–100%).")
        with b2:
            midterm = st.number_input("Midterm Score (/100) *", min_value=0.0, max_value=100.0, value=float(defaults["midterm"]), step=1.0, key=f"mid_{t_key}", help="Most recent midterm exam score (0–100).")
        with b3:
            quiz = st.number_input("Quiz Average (/100) *", min_value=0.0, max_value=100.0, value=float(defaults["quiz"]), step=1.0, key=f"quiz_{t_key}", help="Average score across quizzes completed so far (0–100).")
        with b4:
            study_hours = st.number_input("Weekly Study Hours *", min_value=0.0, max_value=40.0, value=float(defaults["study_hours"]), step=0.5, key=f"hrs_{t_key}", help="Typical self-reported study hours per week (0–40 hrs).")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("#### Section C · Learning Engagement")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            lms_logins = st.number_input("LMS Logins (total) *", min_value=0, max_value=500, value=int(defaults["lms_logins"]), step=1, key=f"log_{t_key}", help="Total platform logins recorded across the term (0–500).")
        with c2:
            forum_posts = st.number_input("Forum Participation", min_value=0, max_value=200, value=int(defaults["forum_posts"]), step=1, key=f"for_{t_key}", help="Optional: discussion forum posts or replies (0–200).")
        with c3:
            resource_access = st.number_input("Resource Accesses", min_value=0, max_value=1000, value=int(defaults["resource_access"]), step=5, key=f"res_{t_key}", help="Optional: learning materials opened in the LMS (0–1000).")
        with c4:
            delay = st.number_input("Submission Delay (days) *", min_value=-7.0, max_value=14.0, value=float(defaults["delay"]), step=0.5, key=f"del_{t_key}", help="Negative = submitted early, 0 = on time, positive = days late (−7 to +14).")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("#### Section D · 12-Week Learning Trends")
        st.caption("Weekly study hours and LMS login activity over the last 12 weeks. Used by the Hybrid CNN-LSTM model to capture declining or improving momentum.")
        use_uniform = st.toggle("Use uniform weekly baseline", value=False, key=f"uni_{t_key}")
        if use_uniform:
            u1, u2 = st.columns(2)
            with u1:
                u_hr = st.number_input("Study hours per week", 0.0, 50.0, float(defaults["study_hours"]), step=0.5, key=f"uhr_{t_key}")
            with u2:
                u_lg = st.number_input("LMS logins per week", 0.0, 100.0, round(float(defaults["lms_logins"]) / 12.0, 1), step=0.5, key=f"ulg_{t_key}")
            weekly_hours_input = [float(u_hr)] * 12
            weekly_logins_input = [float(u_lg)] * 12
        else:
            trend_df = pd.DataFrame(
                [defaults["w_hours"], defaults["w_logins"]],
                columns=[f"W{i}" for i in range(1, 13)],
                index=["Study Hours", "LMS Logins"],
            )
            edited = st.data_editor(
                trend_df,
                column_config={f"W{i}": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5, required=True) for i in range(1, 13)},
                width="stretch",
                key=f"wk_ed_{t_key}",
            )
            weekly_hours_input = [float(v) if pd.notna(v) else 0.0 for v in edited.iloc[0]]
            weekly_logins_input = [float(v) if pd.notna(v) else 0.0 for v in edited.iloc[1]]

        with st.expander("Optional Model Compatibility Fields (Defaults Provided)"):
            st.caption("The existing research model expects these two fields. Default neutral values are applied automatically unless changed.")
            o1, o2 = st.columns(2)
            with o1:
                parent_idx = edu_levels.index(defaults["parent_edu"]) if defaults["parent_edu"] in edu_levels else 0
                parent_edu = st.selectbox("Parental Education", edu_levels, index=parent_idx, key=f"pedu_{t_key}")
            with o2:
                ses_opts = ["Low", "Medium", "High"]
                ses_idx = ses_opts.index(defaults["ses"]) if defaults["ses"] in ses_opts else 1
                ses = st.selectbox("Socioeconomic Status", ses_opts, index=ses_idx, key=f"ses_{t_key}")

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        run_col, opt_col = st.columns([1.4, 2.6], vertical_alignment="center")
        with run_col:
            predict_clicked = st.button("Predict Performance", type="primary", width="stretch", key="assess_predict_btn")
        with opt_col:
            log_gsheets = st.checkbox("Attempt optional Google Sheets logging (if configured)", value=False, key="assess_log_gs")

    # Explicit prediction execution ONLY when Predict button is clicked
    if predict_clicked:
        errors = []
        if not student_id.strip():
            errors.append("Student ID is required.")
        if not student_name.strip():
            errors.append("Student Name is required.")
        if errors:
            for e in errors:
                st.error(e)
        else:
            student_payload = {
                "Gender": gender,
                "Parental_Education": parent_edu,
                "Socioeconomic_Status": ses,
                "Age": int(age),
                "Attendance_Rate": float(attendance),
                "Study_Hours_Per_Week": float(study_hours),
                "Past_Midterm_Score": float(midterm),
                "Quiz_Average": float(quiz),
                "LMS_Logins": int(lms_logins),
                "Forum_Posts": int(forum_posts),
                "Resource_Access_Frequency": int(resource_access),
                "Assignment_Submission_Delay": float(delay),
            }
            with st.spinner("Running assessment and generating plain-language explanations..."):
                try:
                    result = predict_single_student(student_payload, weekly_hours_input, weekly_logins_input, bundle)
                    result["student_id"] = student_id.strip()
                    result["student_name"] = student_name.strip()
                    st.session_state["last_assessment_result"] = result

                    if log_gsheets:
                        ok, msg = log_prediction_to_gsheets(
                            student_name=student_name.strip(),
                            student_data=result["student_data"],
                            predicted_class_ml=result["ml_predicted_class"] or result["predicted_class"],
                            predicted_class_dl=result["dl_predicted_class"] or result["predicted_class"],
                            confidence=result["confidence_pct"],
                            engagement_level=result["weekly_metrics"]["engagement_label"],
                            consistency_score=result["weekly_metrics"]["consistency_score"],
                        )
                        st.session_state["last_gsheets_status"] = (ok, msg)
                    else:
                        st.session_state.pop("last_gsheets_status", None)
                except Exception as exc:
                    st.error(f"Could not complete assessment: {exc}")

    # Display previously computed result until Reset or new prediction
    if "last_assessment_result" in st.session_state:
        res = st.session_state["last_assessment_result"]
        _render_result(res, res.get("student_id", "STD"), res.get("student_name", "Student"))
