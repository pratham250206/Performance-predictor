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

# Official EduPredict Dual Theme Tokens (single source of truth)
# Light: Cloud Sky Blue | Dark: Midnight Blue
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#EAF4FF",
        "bg_secondary": "#F0F6FD",
        "surface": "#F8FBFF",
        "surface_elevated": "#FFFFFF",
        "surface_alt": "#F0F6FD",
        "sidebar_bg": "#DCEBFA",
        "sidebar_hover": "#D3E5F7",
        "nav_text": "#35506B",
        "nav_active_bg": "#CFE3F7",
        "nav_active_text": "#1D5687",
        "border": "#D5E4F2",
        "divider": "#E2EBF4",
        "border_strong": "#BCD2E6",
        "input_bg": "#F8FBFF",
        "input_focus": "#347DBB",
        "disabled": "#8EA4BC",
        "text": "#1C3048",
        "text_secondary": "#657B93",
        "text_muted": "#8092A6",
        "primary": "#347DBB",
        "primary_hover": "#25649B",
        "primary_soft": "#DFEEFC",
        "primary_border": "#B8D5F0",
        "primary_btn_text": "#FFFFFF",
        "secondary_blue": "#6A9FCB",
        "accent_sky": "#78BCEB",
        "green": "#5B9B71",
        "green_soft": "#E3F2E8",
        "green_border": "#C1DFCB",
        "green_text": "#32704C",
        "amber": "#C0A15E",
        "amber_soft": "#F8F0DE",
        "amber_border": "#E8D9B5",
        "amber_text": "#96743B",
        "red": "#BD776F",
        "red_soft": "#F7E7E5",
        "red_border": "#E5C6C2",
        "red_text": "#A85650",
        "chart_grid": "#D5E4F2",
        "chart_font": "#35506B",
        "shadow": "0 2px 6px rgba(28, 48, 72, 0.06), 0 1px 2px rgba(28, 48, 72, 0.04)",
        "shadow_sm": "0 1px 3px rgba(28, 48, 72, 0.045)",
    },
    "dark": {
        "bg": "#080F1B",
        "bg_secondary": "#0B1523",
        "surface": "#101C2D",
        "surface_elevated": "#16253A",
        "surface_alt": "#0B1523",
        "sidebar_bg": "#0D1929",
        "sidebar_hover": "#14243A",
        "nav_text": "#A9BDD3",
        "nav_active_bg": "#193653",
        "nav_active_text": "#8CC4FF",
        "border": "#263A52",
        "divider": "#1E3147",
        "border_strong": "#334C6B",
        "input_bg": "#111F32",
        "input_focus": "#60A5FA",
        "disabled": "#5A7088",
        "text": "#E7F0FC",
        "text_secondary": "#9AAEC5",
        "text_muted": "#778DA7",
        "primary": "#60A5FA",
        "primary_hover": "#8CC4FF",
        "primary_soft": "#193451",
        "primary_border": "#2C527A",
        "primary_btn_text": "#08111F",
        "secondary_blue": "#4D8FCB",
        "accent_sky": "#38BDF8",
        "green": "#76C995",
        "green_soft": "#17372D",
        "green_border": "#275847",
        "green_text": "#8DDBA8",
        "amber": "#D6B46C",
        "amber_soft": "#3B321F",
        "amber_border": "#5D4D2D",
        "amber_text": "#E8C77C",
        "red": "#DB8F87",
        "red_soft": "#432A30",
        "red_border": "#683F48",
        "red_text": "#F0A09A",
        "chart_grid": "#1E3147",
        "chart_font": "#9AAEC5",
        "shadow": "0 2px 8px rgba(0, 0, 0, 0.30)",
        "shadow_sm": "0 1px 3px rgba(0, 0, 0, 0.22)",
    },
}

# Centralized chart palettes (kept separate from UI chrome tokens)
CHART_PALETTE: Dict[str, str] = {
    "primary": "#347DBB",
    "secondary": "#6A9FCB",
    "supporting": "#8DAFCB",
    "high": "#5B9B71",
    "average": "#C0A15E",
    "risk": "#BD776F",
    "neutral": "#8092A6",
}

CHART_SERIES_LIGHT: List[str] = [
    "#347DBB", "#6A9FCB", "#8DAFCB", "#5B9B71", "#C0A15E", "#BD776F", "#8092A6",
]

CHART_SERIES_DARK: List[str] = [
    "#60A5FA", "#4D8FCB", "#7899B8", "#76C995", "#D6B46C", "#DB8F87", "#8EA4BC",
]

RISK_COLORS: Dict[str, str] = {
    "At Risk": "#BD776F",
    "Average Performer": "#C0A15E",
    "High Performer": "#5B9B71",
}

RISK_COLORS_DARK: Dict[str, str] = {
    "At Risk": "#DB8F87",
    "Average Performer": "#D6B46C",
    "High Performer": "#76C995",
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
