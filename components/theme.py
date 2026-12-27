"""Centralized EduPredict dual-theme system: Cloud Sky Blue (Light) & Midnight Blue (Dark)."""

import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    CHART_SERIES_DARK,
    CHART_SERIES_LIGHT,
    RISK_COLORS,
    RISK_COLORS_DARK,
    THEMES,
)


def get_active_theme_name() -> str:
    return st.session_state.get("theme_mode", "light")


def get_theme_tokens(theme_name: str = None):
    name = theme_name or get_active_theme_name()
    return THEMES.get(name, THEMES["light"])


def get_risk_color_map(theme_name: str = None):
    name = theme_name or get_active_theme_name()
    return RISK_COLORS_DARK if name == "dark" else RISK_COLORS


def get_chart_series_palette(theme_name: str = None):
    name = theme_name or get_active_theme_name()
    return CHART_SERIES_DARK if name == "dark" else CHART_SERIES_LIGHT


def inject_theme_css(theme_name: str = None) -> None:
    """Inject single authoritative CSS custom-property theme for Cloud Sky Blue / Midnight Blue."""
    t = get_theme_tokens(theme_name)
    is_dark = (theme_name or get_active_theme_name()) == "dark"
    focus_ring = "rgba(96, 165, 250, 0.24)" if is_dark else "rgba(52, 125, 187, 0.16)"
    btn_text = t["primary_btn_text"]

    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    /* Official EduPredict Dual Theme Tokens */
    --app-bg: {t['bg']};
    --app-bg-secondary: {t['bg_secondary']};
    --surface-primary: {t['surface']};
    --surface-elevated: {t['surface_elevated']};
    --surface-secondary: {t['surface_alt']};
    --sidebar-bg: {t['sidebar_bg']};
    --sidebar-hover: {t['sidebar_hover']};
    --nav-text: {t['nav_text']};
    --nav-active-bg: {t['nav_active_bg']};
    --nav-active-text: {t['nav_active_text']};

    --accent-primary: {t['primary']};
    --accent-hover: {t['primary_hover']};
    --accent-soft: {t['primary_soft']};
    --accent-border: {t['primary_border']};
    --secondary-blue: {t['secondary_blue']};
    --accent-sky: {t['accent_sky']};
    --input-bg: {t['input_bg']};
    --input-focus: {t['input_focus']};
    --disabled-color: {t['disabled']};

    --text-primary: {t['text']};
    --text-secondary: {t['text_secondary']};
    --text-muted: {t['text_muted']};
    --border-subtle: {t['border']};
    --divider: {t['divider']};
    --border-strong: {t['border_strong']};

    --status-high-bg: {t['green_soft']};
    --status-high-border: {t['green_border']};
    --status-high-text: {t['green_text']};

    --status-average-bg: {t['amber_soft']};
    --status-average-border: {t['amber_border']};
    --status-average-text: {t['amber_text']};

    --status-risk-bg: {t['red_soft']};
    --status-risk-border: {t['red_border']};
    --status-risk-text: {t['red_text']};

    --shadow-card: {t['shadow']};
    --shadow-sm: {t['shadow_sm']};

    /* Component aliases */
    --ep-bg: var(--app-bg);
    --ep-surface: var(--surface-primary);
    --ep-surface-alt: var(--surface-secondary);
    --ep-border: var(--border-subtle);
    --ep-border-strong: var(--border-strong);
    --ep-text: var(--text-primary);
    --ep-text-secondary: var(--text-secondary);
    --ep-text-muted: var(--text-muted);
    --ep-primary: var(--accent-primary);
    --ep-primary-hover: var(--accent-hover);
    --ep-primary-soft: var(--accent-soft);
    --ep-primary-border: var(--accent-border);
    --ep-green: {t['green']};
    --ep-green-soft: var(--status-high-bg);
    --ep-green-border: var(--status-high-border);
    --ep-green-text: var(--status-high-text);
    --ep-amber: {t['amber']};
    --ep-amber-soft: var(--status-average-bg);
    --ep-amber-border: var(--status-average-border);
    --ep-amber-text: var(--status-average-text);
    --ep-red: {t['red']};
    --ep-red-soft: var(--status-risk-bg);
    --ep-red-border: var(--status-risk-border);
    --ep-red-text: var(--status-risk-text);
    --ep-shadow: var(--shadow-card);
    --ep-shadow-sm: var(--shadow-sm);
}}

/* Targeted font styling so Streamlit Material Symbols icons stay intact */
html, body, .stApp, p, li, a, input, select, textarea, label, h1, h2, h3, h4, h5, h6, td, th {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}}

.stApp {{
    background-color: var(--app-bg) !important;
    color: var(--text-primary) !important;
    transition: background-color 0.2s ease, color 0.2s ease;
}}

/* Header bar preserving native sidebar collapse/expand control */
[data-testid="stHeader"] {{
    background-color: var(--app-bg) !important;
    height: 2.6rem !important;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{
    visibility: hidden !important;
    height: 0 !important;
}}

.block-container {{
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1440px !important;
}}

/* Typography hierarchy */
h1, h2, h3, h4, h5, h6 {{
    color: var(--text-primary) !important;
    letter-spacing: -0.015em;
    font-weight: 600 !important;
}}
p, li {{
    color: var(--text-secondary);
}}
small, .caption {{
    color: var(--text-muted);
}}
code {{
    background-color: var(--accent-soft) !important;
    color: var(--nav-active-text) !important;
    border: 1px solid var(--accent-border) !important;
    border-radius: 5px;
    padding: 0.1rem 0.35rem;
}}

/* Sidebar shell */
[data-testid="stSidebar"] {{
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border-subtle) !important;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1rem !important;
}}
[data-testid="stSidebarContent"] {{
    background-color: var(--sidebar-bg) !important;
}}
[data-testid="stSidebar"] hr {{
    border-top-color: var(--divider) !important;
}}

/* Sidebar navigation buttons */
[data-testid="stSidebar"] div.stButton > button {{
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
    color: var(--nav-text) !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 0.48rem 0.75rem !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    margin-bottom: 0.12rem !important;
    transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}}
[data-testid="stSidebar"] div.stButton > button:hover {{
    background-color: var(--sidebar-hover) !important;
    color: var(--text-primary) !important;
    border-left-color: var(--secondary-blue) !important;
}}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
    background-color: var(--nav-active-bg) !important;
    color: var(--nav-active-text) !important;
    border: 1px solid var(--accent-border) !important;
    border-left: 3px solid var(--accent-primary) !important;
    font-weight: 600 !important;
}}
[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {{
    background-color: var(--nav-active-bg) !important;
    color: var(--nav-active-text) !important;
    border-left-color: var(--accent-hover) !important;
}}

/* Sidebar theme switcher (compact segmented look) */
[data-testid="stSidebar"] div[role="radiogroup"] {{
    display: flex;
    gap: 0.35rem;
    background-color: var(--app-bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.25rem;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label {{
    flex: 1;
    justify-content: center;
    padding: 0.28rem 0.4rem !important;
    border-radius: 7px !important;
    margin: 0 !important;
    font-size: 0.8rem !important;
    color: var(--text-secondary) !important;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background-color: var(--sidebar-hover) !important;
    color: var(--text-primary) !important;
}}

/* Primary & secondary buttons */
div.stButton > button, div.stDownloadButton > button {{
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    padding: 0.46rem 1rem !important;
    border: 1px solid var(--border-subtle) !important;
    background-color: var(--surface-primary) !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-sm) !important;
    transition: border-color 0.16s ease, background-color 0.16s ease, color 0.16s ease;
}}
div.stButton > button:hover, div.stDownloadButton > button:hover {{
    border-color: var(--accent-primary) !important;
    color: var(--accent-hover) !important;
    background-color: var(--accent-soft) !important;
}}
div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {{
    background-color: var(--accent-primary) !important;
    border-color: var(--accent-primary) !important;
    color: {btn_text} !important;
}}
div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button[kind="primary"]:hover {{
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
    color: {btn_text} !important;
}}
div.stButton > button:disabled, div.stDownloadButton > button:disabled {{
    color: var(--disabled-color) !important;
    border-color: var(--divider) !important;
    background-color: var(--surface-secondary) !important;
}}
div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible {{
    outline: none !important;
    box-shadow: 0 0 0 3px {focus_ring} !important;
    border-color: var(--input-focus) !important;
}}

/* Inputs, dropdowns & popovers (prevents white blocks in Dark mode!) */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input,
textarea {{
    background-color: var(--input-bg) !important;
    border-color: var(--border-subtle) !important;
    border-radius: 9px !important;
    color: var(--text-primary) !important;
}}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within,
textarea:focus {{
    border-color: var(--input-focus) !important;
    box-shadow: 0 0 0 3px {focus_ring} !important;
}}
div[data-baseweb="popover"] > div,
ul[role="listbox"],
div[data-testid="stPopoverBody"] {{
    background-color: var(--surface-elevated) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
}}
li[role="option"] {{
    color: var(--text-primary) !important;
    background-color: transparent !important;
}}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
    background-color: var(--accent-soft) !important;
    color: var(--nav-active-text) !important;
}}

/* Multiselect chips */
span[data-baseweb="tag"] {{
    background-color: var(--accent-soft) !important;
    color: var(--nav-active-text) !important;
    border: 1px solid var(--accent-border) !important;
    border-radius: 6px !important;
}}
span[data-baseweb="tag"] svg {{
    fill: var(--nav-active-text) !important;
}}

/* Labels, sliders, checkboxes, radios & progress bar */
label, [data-testid="stWidgetLabel"] p {{
    color: var(--text-secondary) !important;
}}
div[data-testid="stSlider"] [role="slider"] {{
    background-color: var(--accent-primary) !important;
    border-color: var(--surface-elevated) !important;
}}
div[data-testid="stProgress"] > div > div > div > div {{
    background-color: var(--accent-primary) !important;
}}
input[type="checkbox"]:checked, input[type="radio"]:checked {{
    accent-color: var(--accent-primary) !important;
}}

/* Bulk CSV upload zone */
div[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--accent-soft) !important;
    border: 1.5px dashed var(--secondary-blue) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}}
div[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--accent-primary) !important;
}}
div[data-testid="stFileUploaderDropzone"] svg {{
    color: var(--accent-primary) !important;
    fill: var(--accent-primary) !important;
}}

/* Tabs */
button[data-baseweb="tab"] {{
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: var(--text-muted) !important;
    padding: 0.52rem 0.9rem !important;
}}
button[data-baseweb="tab"]:hover {{
    color: var(--text-primary) !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--accent-primary) !important;
    font-weight: 600 !important;
}}
div[data-baseweb="tab-highlight"] {{
    background-color: var(--accent-primary) !important;
}}

/* Cards, expanders & bordered panels */
div[data-testid="stExpander"] {{
    background-color: var(--surface-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-sm) !important;
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--surface-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    box-shadow: var(--shadow-sm) !important;
}}

/* Dataframes */
div[data-testid="stDataFrame"] {{
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    background-color: var(--surface-primary) !important;
}}

/* Alerts & metric overrides */
div[data-testid="stAlert"] {{
    border-radius: 10px !important;
    border: 1px solid var(--border-subtle) !important;
    background-color: var(--surface-elevated) !important;
    color: var(--text-primary) !important;
}}

hr {{
    border: none !important;
    border-top: 1px solid var(--divider) !important;
    margin: 1.25rem 0 !important;
}}

/* Brand mark & sidebar profile */
.ep-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0.25rem 0.85rem 0.25rem;
    border-bottom: 1px solid var(--divider);
    margin-bottom: 0.75rem;
}}
.ep-logo-mark {{
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background-color: var(--accent-primary);
    color: {btn_text};
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.92rem;
    flex-shrink: 0;
    letter-spacing: -0.02em;
}}
.ep-brand-name {{
    font-size: 1.04rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.15;
}}
.ep-brand-sub {{
    font-size: 0.72rem;
    color: var(--text-muted);
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 175px;
}}

.ep-nav-section {{
    font-size: 0.67rem;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.72rem 0.65rem 0.26rem 0.65rem;
}}

.ep-profile-card {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.6rem 0.65rem;
    border: 1px solid var(--border-subtle);
    border-radius: 11px;
    background-color: var(--surface-primary);
    margin-top: 0.55rem;
}}
.ep-avatar {{
    width: 32px;
    height: 32px;
    border-radius: 9999px;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--nav-active-text);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.74rem;
    font-weight: 700;
    flex-shrink: 0;
}}
.ep-profile-name {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.2;
}}
.ep-profile-role {{
    font-size: 0.72rem;
    color: var(--text-muted);
}}

/* Top header */
.ep-breadcrumb {{
    font-size: 0.76rem;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}}
.ep-page-title {{
    font-size: 1.56rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.2;
    letter-spacing: -0.02em;
}}
.ep-page-desc {{
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 0.3rem 0 0 0;
}}

/* KPI cards with subtle 3px semantic left accent */
.ep-kpi {{
    background-color: var(--surface-primary);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent-primary);
    border-radius: 13px;
    padding: 1.05rem 1.15rem;
    box-shadow: var(--shadow-sm);
    height: 100%;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}}
.ep-kpi:hover {{
    background-color: var(--surface-elevated);
    border-color: var(--border-strong);
}}
.ep-kpi-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.42rem;
}}
.ep-kpi-label {{
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.ep-kpi-dot {{
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    flex-shrink: 0;
}}
.ep-kpi-value {{
    font-size: 1.66rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.15;
    letter-spacing: -0.02em;
}}
.ep-kpi-sub {{
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.3rem;
}}

/* Section headers */
.ep-section-title {{
    font-size: 1.04rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 1.25rem 0 0.2rem 0;
}}
.ep-section-desc {{
    font-size: 0.83rem;
    color: var(--text-secondary);
    margin: 0 0 0.75rem 0;
}}

/* Status & category pills */
.ep-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.2rem 0.62rem;
    border-radius: 9999px;
    border: 1px solid transparent;
    line-height: 1.3;
    white-space: nowrap;
}}
.ep-pill-green {{ background: var(--status-high-bg); color: var(--status-high-text); border-color: var(--status-high-border); }}
.ep-pill-amber {{ background: var(--status-average-bg); color: var(--status-average-text); border-color: var(--status-average-border); }}
.ep-pill-red {{ background: var(--status-risk-bg); color: var(--status-risk-text); border-color: var(--status-risk-border); }}
.ep-pill-blue {{ background: var(--accent-soft); color: var(--nav-active-text); border-color: var(--accent-border); }}
.ep-pill-neutral {{ background: var(--app-bg-secondary); color: var(--text-secondary); border-color: var(--border-subtle); }}

/* Notice & prediction banners */
.ep-banner {{
    padding: 0.82rem 1.05rem;
    border-radius: 12px;
    font-size: 0.85rem;
    line-height: 1.48;
    border: 1px solid var(--border-subtle);
    background-color: var(--surface-primary);
    color: var(--text-secondary);
    margin-bottom: 1rem;
}}
.ep-banner-blue {{ background: var(--accent-soft); border-color: var(--accent-border); color: var(--text-primary); }}
.ep-banner-amber {{ background: var(--status-average-bg); border-color: var(--status-average-border); color: var(--status-average-text); }}
.ep-banner-red {{ background: var(--status-risk-bg); border-color: var(--status-risk-border); color: var(--status-risk-text); }}
.ep-banner-green {{ background: var(--status-high-bg); border-color: var(--status-high-border); color: var(--status-high-text); }}

/* Probability bars */
.ep-prob-row {{
    margin-bottom: 0.65rem;
}}
.ep-prob-header {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-bottom: 0.25rem;
}}
.ep-prob-track {{
    width: 100%;
    height: 8px;
    border-radius: 9999px;
    background-color: var(--app-bg-secondary);
    border: 1px solid var(--border-subtle);
    overflow: hidden;
}}
.ep-prob-fill {{
    height: 100%;
    border-radius: 9999px;
}}

/* Empty states */
.ep-empty {{
    border: 1px dashed var(--border-strong);
    border-radius: 13px;
    padding: 2rem 1.5rem;
    text-align: center;
    background-color: var(--surface-primary);
    margin: 0.75rem 0;
}}
.ep-empty-title {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.3rem;
}}
.ep-empty-desc {{
    font-size: 0.84rem;
    color: var(--text-secondary);
    max-width: 480px;
    margin: 0 auto;
}}

/* Responsive adjustments */
@media (max-width: 1024px) {{
    .block-container {{
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }}
    .ep-page-title {{ font-size: 1.38rem; }}
    .ep-kpi-value {{ font-size: 1.44rem; }}
}}
@media (max-width: 640px) {{
    .block-container {{
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }}
    .ep-page-title {{ font-size: 1.22rem; }}
    .ep-kpi {{ padding: 0.88rem 0.95rem; }}
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, title: str = None, height: int = 340, theme_name: str = None) -> go.Figure:
    """Apply consistent Cloud Sky Blue / Midnight Blue styling to any Plotly figure."""
    t = get_theme_tokens(theme_name)
    layout_kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=get_chart_series_palette(theme_name),
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            color=t["chart_font"],
            size=12,
        ),
        height=height,
        margin=dict(l=20, r=20, t=44 if title else 24, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=t["text_secondary"]),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=t["surface_elevated"],
            bordercolor=t["border"],
            font=dict(color=t["text"], size=12),
        ),
        xaxis=dict(
            gridcolor=t["chart_grid"],
            zerolinecolor=t["border_strong"],
            linecolor=t["border"],
            tickfont=dict(color=t["text_muted"], size=11),
            title_font=dict(color=t["text_secondary"], size=12),
        ),
        yaxis=dict(
            gridcolor=t["chart_grid"],
            zerolinecolor=t["border_strong"],
            linecolor=t["border"],
            tickfont=dict(color=t["text_muted"], size=11),
            title_font=dict(color=t["text_secondary"], size=12),
        ),
    )
    if title is not None:
        layout_kwargs["title"] = dict(
            text=title,
            x=0.0,
            xanchor="left",
            font=dict(size=14, color=t["text"], family="Inter, sans-serif"),
        )
    fig.update_layout(**layout_kwargs)
    return fig
