"""Page 6: Bulk Assessment (reuses utils/batch_predictor.py with previews, duplicate warnings, and light styling)."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import (
    render_banner,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from components.layout import render_model_init_panel
from config.settings import RISK_CLASSES
from services.data_service import get_education_levels
from services.model_service import load_model_bundle, predict_batch_phase3
from services.report_service import sanitize_csv_cells
from utils.batch_predictor import (
    CATEGORIES,
    OPTIONAL,
    REQUIRED,
    WEEKS,
    predict as batch_predict,
    template_csv,
    validate as batch_validate,
)


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    bundle = load_model_bundle()
    if not bundle.get("phase3_ready") and not bundle.get("dl_ready"):
        render_banner(
            "Please initialize prediction models below to run class CSV assessments.",
            tone="amber",
            title="Models Required",
        )
        render_model_init_panel(context_label="Bulk Assessment", key_prefix="bulk_init")
        return

    engine_label = (
        "Phase 3 Weighted Blend (ML+DL, Feature Set F, Temperature Calibrated)"
        if bundle.get("phase3_ready")
        else "Hybrid CNN-LSTM (Phase 2 Legacy)"
    )
    render_banner(
        f"Active batch engine: {engine_label}. Invalid records are never silently discarded — "
        "you will see plain-language validation messages and duplicate warnings before running predictions.",
        tone="blue",
    )

    with st.container(border=True):
        c1, c2 = st.columns([2.2, 1], vertical_alignment="center")
        with c1:
            st.markdown("**Step 1 · Prepare your CSV file**")
            st.caption(
                "Required columns: `Student_Name`, `Gender`, `Age`, `Attendance_Rate`, `Past_Midterm_Score`, "
                "`Quiz_Average`, `Study_Hours_Per_Week`, `LMS_Logins`, `Assignment_Submission_Delay`. "
                "Optional: `Forum_Posts`, `Resource_Access_Frequency`, `Parental_Education`, `Socioeconomic_Status`, and `W1_Study_Hours`–`W12_Study_Hours`."
            )
        with c2:
            st.download_button(
                "Download Sample CSV Template",
                data=template_csv(),
                file_name="edupredict_students_template.csv",
                mime="text/csv",
                width="stretch",
            )

    uploaded_file = st.file_uploader("Upload student CSV", type=["csv"], key="bulk_csv_uploader")
    if uploaded_file is None:
        render_empty_state(
            "No CSV uploaded yet",
            "Download the sample template above, fill in your class roster, and upload it here to validate and preview records.",
        )
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception:
        st.error("Could not read this file. Please make sure it is a valid UTF-8 encoded CSV and try again.")
        return

    # 1. Missing-value summary on raw file
    raw_df.columns = raw_df.columns.str.strip()
    null_counts = raw_df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0]

    # 2. Duplicate record checks (never silently dropped)
    dup_warnings = []
    if "Student_Name" in raw_df.columns:
        dup_names = raw_df[raw_df["Student_Name"].notna() & raw_df["Student_Name"].duplicated(keep=False)]["Student_Name"].unique().tolist()
        if dup_names:
            dup_warnings.append(f"Duplicate Student_Name entries found: {', '.join(map(str, dup_names[:8]))}{'...' if len(dup_names) > 8 else ''}")
    if "Student_ID" in raw_df.columns:
        dup_ids = raw_df[raw_df["Student_ID"].notna() & raw_df["Student_ID"].duplicated(keep=False)]["Student_ID"].unique().tolist()
        if dup_ids:
            dup_warnings.append(f"Duplicate Student_ID entries found: {', '.join(map(str, dup_ids[:8]))}{'...' if len(dup_ids) > 8 else ''}")

    # 3. Validate via existing utils/batch_predictor.validate
    edu_levels = get_education_levels()
    clean_df, errors = batch_validate(raw_df, edu_levels)

    # Preview & Diagnostics
    render_section_header("Step 2 · Validation & Record Preview", f"Detected {len(raw_df)} rows and {len(raw_df.columns)} columns.")
    with st.expander("Preview uploaded records (first 20 rows)", expanded=True):
        st.dataframe(raw_df.head(20), width="stretch", hide_index=True)

    if len(cols_with_nulls) > 0:
        with st.expander(f"Missing Values Detected ({int(cols_with_nulls.sum())} blank cells)", expanded=False):
            st.caption("Optional fields (`Forum_Posts`, `Resource_Access_Frequency`, `Parental_Education`, `Socioeconomic_Status`, weekly study hours) fall back to standard defaults when blank; required fields must be supplied.")
            miss_table = pd.DataFrame({"Column": cols_with_nulls.index, "Missing Cells": cols_with_nulls.values})
            st.dataframe(miss_table, width="stretch", hide_index=True)

    for w in dup_warnings:
        render_banner(w, tone="amber", title="Duplicate Record Warning")

    if errors:
        render_banner(
            "No records were silently discarded. Please fix the validation issues listed below in your CSV and upload it again.",
            tone="red",
            title=f"{len(errors)} Validation Issue(s) Found",
        )
        for err in errors:
            st.markdown(f"- {err}")
        return

    st.success(f"Validation passed for all {len(clean_df)} student record(s). Ready to run bulk assessment.")

    # Step 3: Explicit Run button
    file_sig = f"{uploaded_file.name}_{uploaded_file.size}_{len(clean_df)}"
    run_btn = st.button("Run Bulk Assessment", type="primary", key="bulk_run_btn")

    if run_btn:
        progress = st.progress(0, text="Preparing student features...")
        try:
            model_cols = ["Student_Name", *CATEGORIES, *REQUIRED, *OPTIONAL, *WEEKS]
            progress.progress(30, text="Running production batch inference...")
            if bundle.get("phase3_ready"):
                probs = predict_batch_phase3(clean_df[model_cols], bundle)
            else:
                probs = batch_predict(
                    clean_df[model_cols],
                    bundle["hybrid_model"],
                    bundle["dl_preprocessor"],
                    seq_scaler=bundle.get("dl_seq_scaler"),
                )
            progress.progress(80, text="Compiling results table...")

            best_idx = probs.argmax(axis=1)
            results = pd.DataFrame(
                {
                    "Student": clean_df["Student_Name"].values,
                    "Predicted Category": [RISK_CLASSES[i] for i in best_idx],
                    "Model Confidence %": (probs.max(axis=1) * 100.0).round(1),
                    "At Risk Prob %": (probs[:, 0] * 100.0).round(1),
                    "Average Prob %": (probs[:, 1] * 100.0).round(1),
                    "High Perf Prob %": (probs[:, 2] * 100.0).round(1),
                    "Attendance %": clean_df["Attendance_Rate"].round(1).values,
                    "Avg Delay (d)": clean_df["Assignment_Submission_Delay"].round(1).values,
                }
            ).sort_values("At Risk Prob %", ascending=False).reset_index(drop=True)

            st.session_state["bulk_results"] = results
            st.session_state["bulk_results_sig"] = file_sig
            progress.progress(100, text="Bulk assessment complete.")
            progress.empty()
        except Exception as exc:
            progress.empty()
            st.error(f"Batch prediction failed: {exc}")
            return

    if st.session_state.get("bulk_results_sig") == file_sig and "bulk_results" in st.session_state:
        results = st.session_state["bulk_results"]
        render_section_header(
            "Step 3 · Assessment Results",
            "Model Confidence and category probabilities indicate model certainty, not actual student grades. Review alongside teacher judgment.",
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Processed Students", f"{len(results)}", "Zero rows dropped", tone="blue")
        with k2:
            render_kpi_card("At Risk", f"{int((results['Predicted Category'] == 'At Risk').sum())}", "Review first", tone="red")
        with k3:
            render_kpi_card("Average Performer", f"{int((results['Predicted Category'] == 'Average Performer').sum())}", "Monitor steadily", tone="amber")
        with k4:
            render_kpi_card("High Performer", f"{int((results['Predicted Category'] == 'High Performer').sum())}", "On track", tone="green")

        show_cats = st.multiselect("Filter displayed categories", RISK_CLASSES, default=RISK_CLASSES, key="bulk_filter_cats")
        shown = results[results["Predicted Category"].isin(show_cats)]
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            column_config={
                "Model Confidence %": st.column_config.NumberColumn(format="%.1f%%"),
                "At Risk Prob %": st.column_config.NumberColumn(format="%.1f%%"),
                "Average Prob %": st.column_config.NumberColumn(format="%.1f%%"),
                "High Perf Prob %": st.column_config.NumberColumn(format="%.1f%%"),
                "Attendance %": st.column_config.NumberColumn(format="%.1f%%"),
                "Avg Delay (d)": st.column_config.NumberColumn(format="%+.1f"),
            },
        )

        export_df = sanitize_csv_cells(results)
        st.download_button(
            "Download Full Results CSV",
            data=export_df.to_csv(index=False),
            file_name="edupredict_bulk_assessment_results.csv",
            mime="text/csv",
            type="primary",
        )
