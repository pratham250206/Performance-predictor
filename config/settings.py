"""Central configuration, design tokens, navigation metadata, and labels for EduPredict."""

from typing import Dict, List

APP_NAME = "EduPredict"
APP_TAGLINE = "Explainable Student Performance & Early Warning"
DEFAULT_INSTITUTION_NAME = "EduPredict Demo Institution"
DEFAULT_ACADEMIC_YEARS = ["2025-26", "2024-25"]
DEFAULT_TERMS = ["All Terms", "Fall / Semester 1", "Spring / Semester 2"]
DEFAULT_COHORT_SIZE = 1000
MODELS_DIR = "models/saved"
UI_METADATA_FILE = "ui_metadata.json"
DL_PREPROCESSOR_FILE = "dl_preprocessor.pkl"

# Canonical feature constants shared across services (avoids stale-module ImportErrors on hot reload)
POST_HOC_FEATURES: List[str] = ["Risk_Indication_Index"]
WEEKLY_HOURS_COLS: List[str] = [f"W{i}_Study_Hours" for i in range(1, 13)]
WEEKLY_LOGINS_COLS: List[str] = [f"W{i}_LMS_Logins" for i in range(1, 13)]

# User display profile (non-authenticated demo session)
DEMO_USER = {
    "name": "Academic Coordinator",
    "role": "Demo Workspace",
    "initials": "AC",
    "email": "coordinator@institution.edu",
}

# Navigation registry (10 pages grouped logically)
PAGES: List[Dict[str, str]] = [
    {
        "id": "overview",
        "label": "Overview Dashboard",
        "section": "WORKSPACE",
        "breadcrumb": "Home / Overview Dashboard",
        "description": "Institution-wide snapshot of performance, attendance, and early-warning indicators.",
        "icon": "dashboard",
    },
    {
        "id": "students",
        "label": "Student Management",
        "section": "WORKSPACE",
        "breadcrumb": "Home / Students / Directory",
        "description": "Searchable roster with individual student profiles, 12-week trends, and risk explanations.",
        "icon": "groups",
    },
    {
        "id": "assessment",
        "label": "Individual Assessment",
        "section": "WORKSPACE",
        "breadcrumb": "Home / Assessments / Individual",
        "description": "Run an on-demand academic assessment for a single student with plain-language explanations.",
        "icon": "person_search",
    },
    {
        "id": "classes",
        "label": "Classes & Sections",
        "section": "WORKSPACE",
        "breadcrumb": "Home / Academics / Classes & Sections",
        "description": "Compare departments, classes, and sections on attendance, scores, and weekly engagement.",
        "icon": "class",
    },
    {
        "id": "early_warning",
        "label": "Early Warning System",
        "section": "INTERVENTION",
        "breadcrumb": "Home / Support / Early Warning",
        "description": "Identify students who may benefit from timely academic check-ins and targeted support.",
        "icon": "warning",
    },
    {
        "id": "bulk_assessment",
        "label": "Bulk Assessment",
        "section": "INTERVENTION",
        "breadcrumb": "Home / Assessments / Bulk Upload",
        "description": "Upload a class CSV to validate student records and generate batch performance indicators.",
        "icon": "upload_file",
    },
    {
        "id": "recommendations",
        "label": "Recommendations",
        "section": "INTERVENTION",
        "breadcrumb": "Home / Support / Recommendations",
        "description": "Automated intervention suggestions separated clearly from teacher-recorded actions.",
        "icon": "assignment_turned_in",
    },
    {
        "id": "analytics_reports",
        "label": "Analytics & Reports",
        "section": "INSIGHTS",
        "breadcrumb": "Home / Insights / Analytics & Reports",
        "description": "In-depth attendance, score, engagement trends, advanced correlations, and downloadable briefs.",
        "icon": "analytics",
    },
    {
        "id": "model_insights",
        "label": "Model Insights",
        "section": "ADMINISTRATION",
        "breadcrumb": "Home / Administration / Model Insights",
        "description": "Technical leaderboard, confusion matrices, training curves, and SHAP/LIME explainability.",
        "icon": "insights",
    },
    {
        "id": "settings",
        "label": "Settings",
        "section": "ADMINISTRATION",
        "breadcrumb": "Home / Administration / Settings",
        "description": "Institution display preferences, theme mode, model status, and optional integrations.",
        "icon": "settings",
    },
]

PAGE_BY_ID: Dict[str, Dict[str, str]] = {p["id"]: p for p in PAGES}
RISK_CLASSES: List[str] = ["At Risk", "Average Performer", "High Performer"]

RISK_EXPLANATIONS: Dict[str, str] = {
    "At Risk": "Current academic or engagement indicators suggest the student may benefit from early support.",
    "Average Performer": "Demonstrating steady baseline progress with opportunities to strengthen consistency.",
    "High Performer": "Showing strong attendance, consistent study habits, and solid assessment results.",
}

# Plain-language labels for technical model features
FEATURE_LABELS: Dict[str, str] = {
    "Attendance_Rate": "Attendance Rate",
    "Study_Hours_Per_Week": "Weekly Study Hours",
    "Past_Midterm_Score": "Midterm Score",
    "Quiz_Average": "Quiz Average",
    "LMS_Logins": "LMS Logins",
    "Forum_Posts": "Forum Participation",
    "Resource_Access_Frequency": "Resource Access",
    "Assignment_Submission_Delay": "Assignment Delay",
    "LMS_Efficiency_Score": "Learning Efficiency",
    "Consistency_Index": "Study Consistency",
    "LMS_Engagement_Rate": "LMS Engagement Rate",
    "Risk_Indication_Index": "Composite Risk Indicator",
    "Age": "Student Age",
    "Gender": "Gender",
    "Parental_Education": "Parental Education",
    "Socioeconomic_Status": "Socioeconomic Status",
}

# Semantic design tokens for Light (default) and Dark modes
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#FFFFFF",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "primary": "#2563EB",
        "primary_hover": "#1D4ED8",
        "primary_soft": "#EFF6FF",
        "primary_border": "#BFDBFE",
        "green": "#059669",
        "green_soft": "#ECFDF5",
        "green_border": "#A7F3D0",
        "green_text": "#065F46",
        "amber": "#D97706",
        "amber_soft": "#FFFBEB",
        "amber_border": "#FDE68A",
        "amber_text": "#92400E",
        "red": "#DC2626",
        "red_soft": "#FEF2F2",
        "red_border": "#FECACA",
        "red_text": "#991B1B",
        "chart_grid": "#E2E8F0",
        "chart_font": "#334155",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03)",
        "shadow_sm": "0 1px 2px rgba(15, 23, 42, 0.04)",
    },
    "dark": {
        "bg": "#0F172A",
        "surface": "#1E293B",
        "surface_alt": "#273549",
        "sidebar_bg": "#111827",
        "border": "#334155",
        "border_strong": "#475569",
        "text": "#F1F5F9",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "primary": "#3B82F6",
        "primary_hover": "#60A5FA",
        "primary_soft": "rgba(59, 130, 246, 0.16)",
        "primary_border": "rgba(96, 165, 250, 0.35)",
        "green": "#10B981",
        "green_soft": "rgba(16, 185, 129, 0.14)",
        "green_border": "rgba(52, 211, 153, 0.35)",
        "green_text": "#6EE7B7",
        "amber": "#F59E0B",
        "amber_soft": "rgba(245, 158, 11, 0.14)",
        "amber_border": "rgba(251, 191, 36, 0.35)",
        "amber_text": "#FCD34D",
        "red": "#EF4444",
        "red_soft": "rgba(239, 68, 68, 0.14)",
        "red_border": "rgba(248, 113, 113, 0.35)",
        "red_text": "#FCA5A5",
        "chart_grid": "#334155",
        "chart_font": "#CBD5E1",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.25)",
        "shadow_sm": "0 1px 2px rgba(0, 0, 0, 0.2)",
    },
}

RISK_COLORS: Dict[str, str] = {
    "At Risk": "#DC2626",
    "Average Performer": "#D97706",
    "High Performer": "#059669",
}

RISK_COLORS_DARK: Dict[str, str] = {
    "At Risk": "#EF4444",
    "Average Performer": "#F59E0B",
    "High Performer": "#10B981",
}

# Pre-configured profile templates for Individual Student Assessment
ASSESSMENT_TEMPLATES: Dict[str, Dict] = {
    "Custom (Start from defaults)": {
        "student_id": "STD-1001",
        "name": "Alex Morgan",
        "age": 20,
        "gender": "Female",
        "parent_edu": "Bachelor Degree",
        "ses": "Medium",
        "attendance": 85.0,
        "midterm": 72.0,
        "quiz": 75.0,
        "study_hours": 12.0,
        "lms_logins": 50,
        "forum_posts": 4,
        "resource_access": 120,
        "delay": 0.0,
        "w_hours": [12.0] * 12,
        "w_logins": [4.0] * 12,
    },
    "High Performer Example": {
        "student_id": "STD-1002",
        "name": "Ananya Patel",
        "age": 21,
        "gender": "Female",
        "parent_edu": "Master Degree",
        "ses": "High",
        "attendance": 95.0,
        "midterm": 86.0,
        "quiz": 90.0,
        "study_hours": 18.0,
        "lms_logins": 85,
        "forum_posts": 8,
        "resource_access": 220,
        "delay": -2.5,
        "w_hours": [15.0] * 4 + [18.0] * 4 + [20.0] * 4,
        "w_logins": [6.5] * 4 + [7.0] * 4 + [7.5] * 4,
    },
    "Average / Steady Performer Example": {
        "student_id": "STD-1003",
        "name": "Daniel Kim",
        "age": 20,
        "gender": "Male",
        "parent_edu": "Associate Degree",
        "ses": "Medium",
        "attendance": 78.0,
        "midterm": 65.0,
        "quiz": 68.0,
        "study_hours": 10.0,
        "lms_logins": 45,
        "forum_posts": 3,
        "resource_access": 110,
        "delay": 0.5,
        "w_hours": [10.0] * 12,
        "w_logins": [3.8] * 12,
    },
    "At Risk Example (Declining Activity)": {
        "student_id": "STD-1004",
        "name": "Jordan Rivera",
        "age": 22,
        "gender": "Male",
        "parent_edu": "High School",
        "ses": "Low",
        "attendance": 55.0,
        "midterm": 45.0,
        "quiz": 50.0,
        "study_hours": 4.5,
        "lms_logins": 18,
        "forum_posts": 1,
        "resource_access": 35,
        "delay": 4.2,
        "w_hours": [8.0, 7.0, 6.5, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0],
        "w_logins": [2.5, 2.2, 2.0, 1.8, 1.6, 1.4, 1.3, 1.2, 1.0, 1.0, 1.0, 1.0],
    },
}

MODEL_METRIC_DESCRIPTIONS: Dict[str, str] = {
    "Accuracy": "Share of all students in the evaluation split whose category was predicted correctly.",
    "Precision": "When the model assigns a category (e.g., At Risk), how often that label is correct (macro-averaged across all 3 categories).",
    "Recall": "Out of all students who truly belong to a category, how many the model successfully identified (important for not missing At Risk students).",
    "F1-score": "Balanced harmonic mean of Precision and Recall (macro-averaged). Useful when class sizes are uneven.",
    "ROC-AUC": "How reliably the model ranks students higher for their true category across thresholds (one-vs-rest macro average).",
}
