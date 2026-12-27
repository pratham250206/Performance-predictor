"""Consistent EduPredict SaaS application shell: sidebar, top header, notifications, and model-init card."""

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.cards import pill_html
from config.settings import (
    APP_NAME,
    DEFAULT_ACADEMIC_YEARS,
    DEFAULT_INSTITUTION_NAME,
    DEMO_USER,
    PAGE_BY_ID,
    PAGES,
)
from services.model_service import (
    get_saved_artifacts_status,
    train_and_save_dl_pipeline,
    train_and_save_ml_pipeline,
)


def navigate_to(page_id: str) -> None:
    """Programmatically navigate to any registered page."""
    if page_id in PAGE_BY_ID:
        st.session_state["active_page"] = page_id


def render_sidebar(model_status: Dict[str, Any]) -> str:
    """Render the persistent SaaS sidebar navigation and return active page_id."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGE_BY_ID:
        st.session_state["active_page"] = "overview"

    institution = st.session_state.get("institution_name", DEFAULT_INSTITUTION_NAME)
    active_page = st.session_state["active_page"]

    with st.sidebar:
        # Brand wordmark & institution
        st.markdown(
            f"""
            <div class="ep-brand">
                <div class="ep-logo-mark">EP</div>
                <div style="min-width:0;">
                    <div class="ep-brand-name">{html.escape(APP_NAME)}</div>
                    <div class="ep-brand-sub" title="{html.escape(institution)}">{html.escape(institution)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Grouped navigation
        seen_sections = []
        for page in PAGES:
            sec = page["section"]
            if sec not in seen_sections:
                seen_sections.append(sec)
                st.markdown(f'<div class="ep-nav-section">{html.escape(sec)}</div>', unsafe_allow_html=True)

            is_active = page["id"] == active_page
            if st.button(
                page["label"],
                key=f"nav_{page['id']}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page["id"]
                st.rerun()

        # Compact theme switcher, status & profile footer
        st.markdown("<hr>", unsafe_allow_html=True)
        cur_theme = st.session_state.get("theme_mode", "light")
        if st.session_state.get("sidebar_theme_radio") != cur_theme:
            st.session_state["sidebar_theme_radio"] = cur_theme

        def _on_sidebar_theme_change() -> None:
            chosen = st.session_state["sidebar_theme_radio"]
            st.session_state["theme_mode"] = chosen
            if "set_theme_radio" in st.session_state:
                st.session_state["set_theme_radio"] = chosen

        st.markdown(
            '<div style="font-size:0.74rem; color:var(--text-muted); margin-bottom:0.25rem; font-weight:500;">Appearance</div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Appearance theme",
            options=["light", "dark"],
            format_func=lambda x: "Light" if x == "light" else "Dark",
            horizontal=True,
            label_visibility="collapsed",
            key="sidebar_theme_radio",
            on_change=_on_sidebar_theme_change,
        )

        m_tone = "green" if (model_status.get("phase3_ready") or (model_status["ml_ready"] and model_status["dl_ready"])) else "amber" if model_status["ml_ready"] else "neutral"
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; padding:0.35rem 0.25rem 0; font-size:0.76rem; color:var(--ep-text-muted);">
                <span>Models</span>
                {pill_html(model_status["status_label"], m_tone)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ep-profile-card">
                <div class="ep-avatar">{html.escape(DEMO_USER['initials'])}</div>
                <div style="min-width:0;">
                    <div class="ep-profile-name">{html.escape(DEMO_USER['name'])}</div>
                    <div class="ep-profile-role">{html.escape(DEMO_USER['role'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]


def render_top_header(page_id: str, df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    """Render top header with title, breadcrumb, session selector, notifications, and quick search."""
    page = PAGE_BY_ID[page_id]
    at_risk_count = int((df["Risk_Level"] == "At Risk").sum()) if not df.empty else 0
    declining_count = int(df["Is_Declining_Activity"].sum()) if "Is_Declining_Activity" in df.columns else 0

    left, right = st.columns([2.2, 1.8], vertical_alignment="center")

    with left:
        st.markdown(
            f"""
            <div class="ep-breadcrumb">{html.escape(page['breadcrumb'])}</div>
            <h1 class="ep-page-title">{html.escape(page['label'])}</h1>
            <p class="ep-page-desc">{html.escape(page['description'])}</p>
            """,
            unsafe_allow_html=True,
        )

    with right:
        c1, c2, c3 = st.columns([1.2, 0.9, 0.7], vertical_alignment="center")
        with c1:
            years = ["All Years"] + DEFAULT_ACADEMIC_YEARS
            cur_year = st.session_state.get("global_academic_year", "All Years")
            idx = years.index(cur_year) if cur_year in years else 0
            selected_year = st.selectbox(
                "Academic Session",
                years,
                index=idx,
                key="header_academic_year",
                label_visibility="collapsed",
                help="Filter workspace views by academic year.",
            )
            st.session_state["global_academic_year"] = selected_year

        with c2:
            if hasattr(st, "popover"):
                with st.popover(f"Alerts ({at_risk_count})", width="stretch"):
                    st.markdown("**Cohort Notifications (Demo Data)**")
                    st.caption(f"{at_risk_count} students are classified as At Risk and may benefit from review.")
                    st.caption(f"{declining_count} students show declining 12-week study activity.")
                    if not model_status["ml_ready"]:
                        st.caption("Prediction models are not initialized yet. Open Model Insights or Assessment to initialize.")
                    if st.button("Open Early Warning System", key="notif_go_ew", width="stretch"):
                        navigate_to("early_warning")
                        st.rerun()
            else:
                if st.button(f"Alerts ({at_risk_count})", key="notif_btn_ew", width="stretch"):
                    navigate_to("early_warning")
                    st.rerun()

        with c3:
            if st.button("Settings", key="header_go_settings", width="stretch"):
                navigate_to("settings")
                st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)


def render_model_init_panel(context_label: str = "live predictions", key_prefix: str = "init") -> bool:
    """
    Controlled model initialization workflow so the app starts instantaneously without training.
    Returns True if any model training ran and finished (caller can rerun).
    """
    status = get_saved_artifacts_status()
    with st.container(border=True):
        st.markdown(f"#### Initialize Prediction Models for {context_label.title()}")
        st.markdown(
            "EduPredict does **not** automatically train models on startup or page load. "
            "Choose a controlled initialization mode below to train and cache models locally in `models/saved/`."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Fast Setup — Traditional ML Suite (7 Models)**")
            st.caption("Trains Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM, Naive Bayes, and KNN (~3–8 seconds). Enables Individual Assessment & SHAP/LIME explanations.")
            btn_ml = st.button(
                "Initialize ML Models" if not status["ml_ready"] else "Retrain ML Models",
                key=f"{key_prefix}_ml_btn",
                type="primary" if not status["ml_ready"] else "secondary",
                width="stretch",
            )
        with c2:
            st.markdown("**Full Suite — Deep Learning Models (MLP + Hybrid CNN-LSTM)**")
            st.caption("Trains both PyTorch neural networks on tabular + 12-week sequence logs (40 epochs max with early stopping). Required for Bulk Assessment hybrid scoring.")
            epochs = st.number_input(
                "Max epochs",
                min_value=5,
                max_value=60,
                value=40,
                step=5,
                key=f"{key_prefix}_dl_epochs",
                help="Training stops early automatically if validation loss stops improving.",
            )
            btn_dl = st.button(
                "Train Deep Learning Models" if not status["dl_ready"] else "Retrain Deep Learning Models",
                key=f"{key_prefix}_dl_btn",
                type="primary" if (status["ml_ready"] and not status["dl_ready"]) else "secondary",
                width="stretch",
            )

        if btn_ml:
            with st.spinner("Training 7 traditional ML models and saving artifacts..."):
                train_and_save_ml_pipeline()
            st.success("ML models trained and saved to `models/saved/`.")
            st.rerun()

        if btn_dl:
            with st.spinner(f"Training MLP & Hybrid CNN-LSTM (up to {epochs} epochs)..."):
                train_and_save_dl_pipeline(epochs=int(epochs))
            st.success("Deep Learning models trained and saved to `models/saved/`.")
            st.rerun()

    return False
