"""Enterprise Light (default) / Dark CSS theme system and Plotly figure styling helper."""

import plotly.graph_objects as go
import streamlit as st

from config.settings import RISK_COLORS, RISK_COLORS_DARK, THEMES


def get_active_theme_name() -> str:
    return st.session_state.get("theme_mode", "light")


def get_theme_tokens(theme_name: str = None):
    name = theme_name or get_active_theme_name()
    return THEMES.get(name, THEMES["light"])


def get_risk_color_map(theme_name: str = None):
    name = theme_name or get_active_theme_name()
    return RISK_COLORS_DARK if name == "dark" else RISK_COLORS


def inject_theme_css(theme_name: str = None) -> None:
    """Inject restrained, SaaS-grade styling without breaking Streamlit icon fonts or sidebar controls."""
    t = get_theme_tokens(theme_name)
    is_dark = (theme_name or get_active_theme_name()) == "dark"

    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --ep-bg: {t['bg']};
    --ep-surface: {t['surface']};
    --ep-surface-alt: {t['surface_alt']};
    --ep-border: {t['border']};
    --ep-border-strong: {t['border_strong']};
    --ep-text: {t['text']};
    --ep-text-secondary: {t['text_secondary']};
    --ep-text-muted: {t['text_muted']};
    --ep-primary: {t['primary']};
    --ep-primary-hover: {t['primary_hover']};
    --ep-primary-soft: {t['primary_soft']};
    --ep-primary-border: {t['primary_border']};
    --ep-green: {t['green']};
    --ep-green-soft: {t['green_soft']};
    --ep-green-border: {t['green_border']};
    --ep-green-text: {t['green_text']};
    --ep-amber: {t['amber']};
    --ep-amber-soft: {t['amber_soft']};
    --ep-amber-border: {t['amber_border']};
    --ep-amber-text: {t['amber_text']};
    --ep-red: {t['red']};
    --ep-red-soft: {t['red_soft']};
    --ep-red-border: {t['red_border']};
    --ep-red-text: {t['red_text']};
    --ep-shadow: {t['shadow']};
    --ep-shadow-sm: {t['shadow_sm']};
}}

/* Targeted font styling so Material Symbols icons are preserved */
html, body, .stApp, p, li, a, input, select, textarea, label, h1, h2, h3, h4, h5, h6, td, th {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}}

.stApp {{
    background-color: var(--ep-bg) !important;
    color: var(--ep-text) !important;
}}

/* Keep Streamlit header usable so sidebar toggle button stays accessible when collapsed */
[data-testid="stHeader"] {{
    background-color: transparent !important;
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

/* Typography */
h1, h2, h3, h4, h5, h6 {{
    color: var(--ep-text) !important;
    letter-spacing: -0.015em;
    font-weight: 600 !important;
}}
p, li {{
    color: var(--ep-text-secondary);
}}
small, .caption {{
    color: var(--ep-text-muted);
}}

/* Sidebar shell */
[data-testid="stSidebar"] {{
    background-color: {t['sidebar_bg']} !important;
    border-right: 1px solid var(--ep-border) !important;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1rem !important;
}}
[data-testid="stSidebarContent"] {{
    background-color: {t['sidebar_bg']} !important;
}}

/* Sidebar nav buttons */
[data-testid="stSidebar"] div.stButton > button {{
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--ep-text-secondary) !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 0.48rem 0.75rem !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    margin-bottom: 0.1rem !important;
    transition: background-color 0.15s ease, color 0.15s ease;
}}
[data-testid="stSidebar"] div.stButton > button:hover {{
    background-color: var(--ep-surface-alt) !important;
    color: var(--ep-text) !important;
    border-color: transparent !important;
}}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
    background-color: var(--ep-primary-soft) !important;
    color: var(--ep-primary) !important;
    border: 1px solid var(--ep-primary-border) !important;
    font-weight: 600 !important;
}}
[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {{
    background-color: var(--ep-primary-soft) !important;
    color: var(--ep-primary-hover) !important;
}}

/* Main buttons */
div.stButton > button, div.stDownloadButton > button {{
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    padding: 0.45rem 1rem !important;
    border: 1px solid var(--ep-border-strong) !important;
    background-color: var(--ep-surface) !important;
    color: var(--ep-text) !important;
    box-shadow: var(--ep-shadow-sm) !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}}
div.stButton > button:hover, div.stDownloadButton > button:hover {{
    border-color: var(--ep-primary) !important;
    color: var(--ep-primary) !important;
    background-color: var(--ep-primary-soft) !important;
}}
div.stButton > button[kind="primary"] {{
    background-color: var(--ep-primary) !important;
    border-color: var(--ep-primary) !important;
    color: #FFFFFF !important;
}}
div.stButton > button[kind="primary"]:hover {{
    background-color: var(--ep-primary-hover) !important;
    border-color: var(--ep-primary-hover) !important;
    color: #FFFFFF !important;
}}
div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible {{
    outline: 2px solid var(--ep-primary) !important;
    outline-offset: 2px !important;
}}

/* Form controls */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input,
textarea {{
    background-color: var(--ep-surface) !important;
    border-color: var(--ep-border-strong) !important;
    border-radius: 8px !important;
    color: var(--ep-text) !important;
}}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {{
    border-color: var(--ep-primary) !important;
    box-shadow: 0 0 0 2px {'rgba(59,130,246,0.25)' if is_dark else 'rgba(37,99,235,0.12)'} !important;
}}

/* Tabs */
button[data-baseweb="tab"] {{
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: var(--ep-text-secondary) !important;
    padding: 0.5rem 0.9rem !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--ep-primary) !important;
    font-weight: 600 !important;
}}
div[data-baseweb="tab-highlight"] {{
    background-color: var(--ep-primary) !important;
}}

/* Expanders */
div[data-testid="stExpander"] {{
    background-color: var(--ep-surface) !important;
    border: 1px solid var(--ep-border) !important;
    border-radius: 10px !important;
    box-shadow: var(--ep-shadow-sm) !important;
}}

/* Dataframes */
div[data-testid="stDataFrame"] {{
    border: 1px solid var(--ep-border) !important;
    border-radius: 10px !important;
    background-color: var(--ep-surface) !important;
}}

/* Borders on st.container(border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--ep-surface) !important;
    border-color: var(--ep-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--ep-shadow-sm) !important;
}}

/* Dividers */
hr {{
    border: none !important;
    border-top: 1px solid var(--ep-border) !important;
    margin: 1.25rem 0 !important;
}}

/* Custom SaaS Components */
.ep-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0.25rem 0.85rem 0.25rem;
    border-bottom: 1px solid var(--ep-border);
    margin-bottom: 0.85rem;
}}
.ep-logo-mark {{
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background-color: var(--ep-primary);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    flex-shrink: 0;
    letter-spacing: -0.02em;
}}
.ep-brand-name {{
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ep-text);
    line-height: 1.15;
}}
.ep-brand-sub {{
    font-size: 0.72rem;
    color: var(--ep-text-muted);
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 175px;
}}

.ep-nav-section {{
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--ep-text-muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.75rem 0.65rem 0.25rem 0.65rem;
}}

.ep-profile-card {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.6rem 0.65rem;
    border: 1px solid var(--ep-border);
    border-radius: 10px;
    background-color: var(--ep-surface-alt);
    margin-top: 0.5rem;
}}
.ep-avatar {{
    width: 32px;
    height: 32px;
    border-radius: 9999px;
    background-color: var(--ep-primary-soft);
    border: 1px solid var(--ep-primary-border);
    color: var(--ep-primary);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 700;
    flex-shrink: 0;
}}
.ep-profile-name {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--ep-text);
    line-height: 1.2;
}}
.ep-profile-role {{
    font-size: 0.72rem;
    color: var(--ep-text-muted);
}}

/* Top header */
.ep-header {{
    padding-bottom: 1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--ep-border);
}}
.ep-breadcrumb {{
    font-size: 0.76rem;
    color: var(--ep-text-muted);
    margin-bottom: 0.25rem;
}}
.ep-page-title {{
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--ep-text);
    margin: 0;
    line-height: 1.2;
    letter-spacing: -0.02em;
}}
.ep-page-desc {{
    font-size: 0.9rem;
    color: var(--ep-text-secondary);
    margin: 0.3rem 0 0 0;
}}

/* KPI Card */
.ep-kpi {{
    background-color: var(--ep-surface);
    border: 1px solid var(--ep-border);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    box-shadow: var(--ep-shadow-sm);
    height: 100%;
    transition: border-color 0.15s ease;
}}
.ep-kpi:hover {{
    border-color: var(--ep-border-strong);
}}
.ep-kpi-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.45rem;
}}
.ep-kpi-label {{
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ep-text-muted);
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
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--ep-text);
    line-height: 1.15;
    letter-spacing: -0.02em;
}}
.ep-kpi-sub {{
    font-size: 0.78rem;
    color: var(--ep-text-secondary);
    margin-top: 0.3rem;
}}

/* Standard Surface Card */
.ep-card {{
    background-color: var(--ep-surface);
    border: 1px solid var(--ep-border);
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
    box-shadow: var(--ep-shadow-sm);
    margin-bottom: 1rem;
}}
.ep-card-title {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--ep-text);
    margin: 0 0 0.25rem 0;
}}
.ep-card-sub {{
    font-size: 0.82rem;
    color: var(--ep-text-muted);
    margin: 0 0 0.85rem 0;
}}

/* Section header */
.ep-section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ep-text);
    margin: 1.25rem 0 0.2rem 0;
}}
.ep-section-desc {{
    font-size: 0.83rem;
    color: var(--ep-text-muted);
    margin: 0 0 0.75rem 0;
}}

/* Status / Risk Pills */
.ep-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 9999px;
    border: 1px solid transparent;
    line-height: 1.3;
    white-space: nowrap;
}}
.ep-pill-green {{ background: var(--ep-green-soft); color: var(--ep-green-text); border-color: var(--ep-green-border); }}
.ep-pill-amber {{ background: var(--ep-amber-soft); color: var(--ep-amber-text); border-color: var(--ep-amber-border); }}
.ep-pill-red {{ background: var(--ep-red-soft); color: var(--ep-red-text); border-color: var(--ep-red-border); }}
.ep-pill-blue {{ background: var(--ep-primary-soft); color: var(--ep-primary); border-color: var(--ep-primary-border); }}
.ep-pill-neutral {{ background: var(--ep-surface-alt); color: var(--ep-text-secondary); border-color: var(--ep-border); }}

/* Notice banners */
.ep-banner {{
    padding: 0.75rem 1rem;
    border-radius: 10px;
    font-size: 0.84rem;
    line-height: 1.45;
    border: 1px solid var(--ep-border);
    background-color: var(--ep-surface);
    color: var(--ep-text-secondary);
    margin-bottom: 1rem;
}}
.ep-banner-blue {{ background: var(--ep-primary-soft); border-color: var(--ep-primary-border); color: var(--ep-text); }}
.ep-banner-amber {{ background: var(--ep-amber-soft); border-color: var(--ep-amber-border); color: var(--ep-amber-text); }}
.ep-banner-red {{ background: var(--ep-red-soft); border-color: var(--ep-red-border); color: var(--ep-red-text); }}
.ep-banner-green {{ background: var(--ep-green-soft); border-color: var(--ep-green-border); color: var(--ep-green-text); }}

/* Progress bars for probabilities */
.ep-prob-row {{
    margin-bottom: 0.65rem;
}}
.ep-prob-header {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--ep-text-secondary);
    margin-bottom: 0.25rem;
}}
.ep-prob-track {{
    width: 100%;
    height: 8px;
    border-radius: 9999px;
    background-color: var(--ep-surface-alt);
    overflow: hidden;
}}
.ep-prob-fill {{
    height: 100%;
    border-radius: 9999px;
}}

/* Empty state */
.ep-empty {{
    border: 1px dashed var(--ep-border-strong);
    border-radius: 12px;
    padding: 2rem 1.5rem;
    text-align: center;
    background-color: var(--ep-surface);
    margin: 0.75rem 0;
}}
.ep-empty-title {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--ep-text);
    margin-bottom: 0.3rem;
}}
.ep-empty-desc {{
    font-size: 0.84rem;
    color: var(--ep-text-muted);
    max-width: 480px;
    margin: 0 auto;
}}

/* Responsive adjustments */
@media (max-width: 1024px) {{
    .block-container {{
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }}
    .ep-page-title {{
        font-size: 1.38rem;
    }}
    .ep-kpi-value {{
        font-size: 1.45rem;
    }}
}}
@media (max-width: 640px) {{
    .block-container {{
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }}
    .ep-page-title {{
        font-size: 1.22rem;
    }}
    .ep-kpi {{
        padding: 0.85rem 0.95rem;
    }}
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, title: str = None, height: int = 340, theme_name: str = None) -> go.Figure:
    """Apply consistent clean Light/Dark SaaS styling to any Plotly figure (including SHAP/LIME outputs)."""
    t = get_theme_tokens(theme_name)
    layout_kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=t["chart_font"], size=12),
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
            bgcolor=t["surface"],
            bordercolor=t["border"],
            font=dict(color=t["text"], size=12),
        ),
        xaxis=dict(
            gridcolor=t["chart_grid"],
            zerolinecolor=t["border_strong"],
            linecolor=t["border"],
            tickfont=dict(color=t["text_secondary"], size=11),
            title_font=dict(color=t["text_secondary"], size=12),
        ),
        yaxis=dict(
            gridcolor=t["chart_grid"],
            zerolinecolor=t["border_strong"],
            linecolor=t["border"],
            tickfont=dict(color=t["text_secondary"], size=11),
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
