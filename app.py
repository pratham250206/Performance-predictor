"""EduPredict — Explainable AI Student Performance Prediction & Early Warning Platform.

Clean SaaS application entrypoint and modular page router.
Backend ML/DL/XAI modules under data/, models/, and utils/ are preserved untouched.
"""

import streamlit as st

from components.layout import render_sidebar, render_top_header
from components.theme import inject_theme_css
from config.settings import APP_NAME, DEFAULT_INSTITUTION_NAME
from services.data_service import load_cohort_directory
from services.model_service import get_saved_artifacts_status
from views import (
    analytics_reports,
    assessment,
    bulk_assessment,
    classes,
    early_warning,
    model_insights,
    overview,
    recommendations,
    settings,
    students,
)

# Page configuration (must be the first Streamlit call)
st.set_page_config(
    page_title=f"{APP_NAME} — Student Performance & Early Warning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session defaults safely
st.session_state.setdefault("theme_mode", "light")
st.session_state.setdefault("institution_name", DEFAULT_INSTITUTION_NAME)
st.session_state.setdefault("global_academic_year", "All Years")
st.session_state.setdefault("active_page", "overview")

# Inject clean Light (default) or Dark enterprise SaaS theme
inject_theme_css(st.session_state["theme_mode"])

# Load cached cohort directory & lightweight disk status check (NO training on startup!)
cohort_df = load_cohort_directory()
model_status = get_saved_artifacts_status()

# Persistent application shell
active_page = render_sidebar(model_status)
render_top_header(active_page, cohort_df, model_status)

# Route to modular page view
PAGE_RENDERERS = {
    "overview": overview.render,
    "students": students.render,
    "assessment": assessment.render,
    "classes": classes.render,
    "early_warning": early_warning.render,
    "bulk_assessment": bulk_assessment.render,
    "recommendations": recommendations.render,
    "analytics_reports": analytics_reports.render,
    "model_insights": model_insights.render,
    "settings": settings.render,
}

PAGE_RENDERERS[active_page](cohort_df, model_status)
