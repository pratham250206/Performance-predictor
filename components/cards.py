"""Reusable UI building blocks: KPI cards, badges, banners, section headers, empty states."""

import html
from typing import Optional

import streamlit as st

from components.theme import get_theme_tokens


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    tone: str = "neutral",
) -> None:
    """Render a clean, uncluttered KPI card with a subtle status dot."""
    t = get_theme_tokens()
    dot_colors = {
        "blue": t["primary"],
        "green": t["green"],
        "amber": t["amber"],
        "red": t["red"],
        "neutral": t["text_muted"],
    }
    dot = dot_colors.get(tone, t["text_muted"])
    sub_html = f'<div class="ep-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="ep-kpi" style="border-left-color:{dot};">
            <div class="ep-kpi-top">
                <span class="ep-kpi-label">{html.escape(label)}</span>
                <span class="ep-kpi-dot" style="background-color:{dot};"></span>
            </div>
            <div class="ep-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: Optional[str] = None) -> None:
    desc_html = f'<p class="ep-section-desc">{html.escape(description)}</p>' if description else ""
    st.markdown(
        f'<div class="ep-section-title">{html.escape(title)}</div>{desc_html}',
        unsafe_allow_html=True,
    )


def pill_html(text: str, tone: str = "neutral") -> str:
    cls = {
        "green": "ep-pill-green",
        "amber": "ep-pill-amber",
        "red": "ep-pill-red",
        "blue": "ep-pill-blue",
        "neutral": "ep-pill-neutral",
    }.get(tone, "ep-pill-neutral")
    return f'<span class="ep-pill {cls}">{html.escape(text)}</span>'


def risk_tone(risk_label: str) -> str:
    if risk_label == "At Risk":
        return "red"
    if risk_label == "Average Performer":
        return "amber"
    if risk_label == "High Performer":
        return "green"
    return "neutral"


def priority_tone(priority: str) -> str:
    p = (priority or "").lower()
    if p in ("critical", "high"):
        return "red"
    if p in ("medium", "moderate"):
        return "amber"
    if p in ("enrichment", "low"):
        return "green"
    return "blue"


def render_banner(message: str, tone: str = "blue", title: Optional[str] = None) -> None:
    cls = {
        "blue": "ep-banner-blue",
        "amber": "ep-banner-amber",
        "red": "ep-banner-red",
        "green": "ep-banner-green",
    }.get(tone, "")
    prefix = f"<strong>{html.escape(title)}:</strong> " if title else ""
    st.markdown(
        f'<div class="ep-banner {cls}">{prefix}{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="ep-empty">
            <div class="ep-empty-title">{html.escape(title)}</div>
            <div class="ep-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(probabilities, labels=None) -> None:
    """Render clearly labelled predicted class probability bars (NOT actual performance)."""
    t = get_theme_tokens()
    labels = labels or ["At Risk", "Average Performer", "High Performer"]
    colors = [t["red"], t["amber"], t["green"]]
    rows = []
    for label, prob, color in zip(labels, probabilities, colors):
        pct = float(prob) * 100.0
        rows.append(
            f"""
            <div class="ep-prob-row">
                <div class="ep-prob-header">
                    <span>{html.escape(label)}</span>
                    <span><strong>{pct:.1f}%</strong></span>
                </div>
                <div class="ep-prob-track">
                    <div class="ep-prob-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%; background-color:{color};"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_demo_notice(extra: str = "") -> None:
    msg = (
        "Showing synthetic/demo cohort data inspired by educational LMS logs (not live institutional records). "
        "Predictions are decision-support indicators, not final judgments about students."
    )
    if extra:
        msg = f"{msg} {extra}"
    render_banner(msg, tone="blue", title="Demo Data & Decision Support")
