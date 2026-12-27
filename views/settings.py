"""Page 10: Settings (every control is functional; no secrets exposed)."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import pill_html, render_section_header
from components.layout import render_model_init_panel
from config.settings import DEFAULT_ACADEMIC_YEARS, DEFAULT_INSTITUTION_NAME, MODELS_DIR
from services.data_service import get_gsheets_status


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            render_section_header("Institution Profile & Session", "Displayed in the sidebar and exported institution summary reports.")
            inst_input = st.text_input(
                "Institution Display Name",
                value=st.session_state.get("institution_name", DEFAULT_INSTITUTION_NAME),
                key="set_inst_name",
            )
            years = ["All Years"] + DEFAULT_ACADEMIC_YEARS
            cur_year = st.session_state.get("global_academic_year", "All Years")
            year_input = st.selectbox(
                "Default Academic Session",
                years,
                index=years.index(cur_year) if cur_year in years else 0,
                key="set_acad_year",
            )
            if st.button("Save Workspace Preferences", type="primary", key="set_save_prefs"):
                st.session_state["institution_name"] = inst_input.strip() or DEFAULT_INSTITUTION_NAME
                st.session_state["global_academic_year"] = year_input
                st.success("Preferences updated for this session.")
                st.rerun()

        with st.container(border=True):
            render_section_header("Appearance", "Switch seamlessly between Cloud Sky Blue (Light) and Midnight Blue (Dark). Also accessible in the sidebar.")
            cur_theme = st.session_state.get("theme_mode", "light")
            if st.session_state.get("set_theme_radio") != cur_theme:
                st.session_state["set_theme_radio"] = cur_theme

            def _on_settings_theme_change() -> None:
                chosen = st.session_state["set_theme_radio"]
                st.session_state["theme_mode"] = chosen
                if "sidebar_theme_radio" in st.session_state:
                    st.session_state["sidebar_theme_radio"] = chosen

            st.radio(
                "Color Theme",
                options=["light", "dark"],
                format_func=lambda x: "Light — Cloud Sky Blue (Default)" if x == "light" else "Dark — Midnight Blue",
                key="set_theme_radio",
                on_change=_on_settings_theme_change,
            )

    with c2:
        with st.container(border=True):
            render_section_header("Data Source Status", "Current cohort loaded in Streamlit cache.")
            st.markdown(
                f"**Source:** Synthetic Demo Cohort (`data/student_data_generator.py`) {pill_html('Demo Data', 'blue')}",
                unsafe_allow_html=True,
            )
            st.caption(f"Records cached: **{len(df):,} students** · 12 weeks of simulated study & LMS logs · Seed: `42`")
            st.caption("Sensitive demographic fields (`Parental_Education`, `Socioeconomic_Status`) are retained only for compatibility with the existing research models and hidden from standard teacher-facing tables.")

        with st.container(border=True):
            render_section_header("Optional Google Sheets Integration", "Connection check only — credentials and secrets are never displayed.")
            gs = get_gsheets_status()
            tone = "green" if gs["configured"] else "neutral"
            st.markdown(f"**Status:** {pill_html(gs['status_label'], tone)}", unsafe_allow_html=True)
            st.caption(gs["message"])
            with st.expander("Setup instructions"):
                st.markdown(
                    "1. Install optional dependency `st-gsheets-connection` (included in `requirements.txt`).\n"
                    "2. Create a Google Cloud Service Account and enable Google Sheets & Drive APIs.\n"
                    "3. Share your destination sheet with the service account email (Editor access).\n"
                    "4. Add `[connections.gsheets]` credentials to `.streamlit/secrets.toml` (gitignored)."
                )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_section_header("Model Artifacts Status", f"Local artifact directory: `{MODELS_DIR}/`")
        m_tone = "green" if (model_status["ml_ready"] and model_status["dl_ready"]) else "amber" if model_status["ml_ready"] else "neutral"
        st.markdown(
            f"**Status:** {pill_html(model_status['status_label'], m_tone)} &nbsp;·&nbsp; "
            f"**Last Trained:** {model_status.get('trained_at') or 'Not trained yet'}",
            unsafe_allow_html=True,
        )
        confirm = st.checkbox("Show model initialization / retraining controls", value=False, key="set_show_retrain")
        if confirm:
            render_model_init_panel(context_label="Settings Model Management", key_prefix="set_ctrl")
