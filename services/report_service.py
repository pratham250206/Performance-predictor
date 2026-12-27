"""Report generation wrappers reusing AcademicReportGenerator plus CSV/summary builders."""

import datetime
from typing import Any, Dict, List

import pandas as pd

from utils.report_generator import AcademicReportGenerator


def sanitize_csv_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Prevent spreadsheet formula injection in exported text columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype(str).str.replace(r"^([=+\-@])", r"'\1", regex=True)
    return out


def build_student_html_report(
    student_id: str,
    features: Dict[str, Any],
    prediction: str,
    probabilities: List[float],
    explanation_list: List,
    recommendations: Dict[str, Any],
) -> str:
    """Delegate to existing AcademicReportGenerator.generate_html_report."""
    return AcademicReportGenerator.generate_html_report(
        student_id=student_id,
        features=features,
        prediction=prediction,
        probabilities=probabilities,
        explanation_list=explanation_list,
        recommendations=recommendations,
    )


def build_student_markdown_report(
    student_id: str,
    features: Dict[str, Any],
    prediction: str,
    probabilities: List[float],
    recommendations: Dict[str, Any],
) -> str:
    """Delegate to existing AcademicReportGenerator.generate_markdown_report."""
    return AcademicReportGenerator.generate_markdown_report(
        student_id=student_id,
        features=features,
        prediction=prediction,
        probabilities=probabilities,
        recommendations=recommendations,
    )


def build_class_report_markdown(df: pd.DataFrame, title: str, filters_note: str = "") -> str:
    """Compile a concise class/section academic summary report in Markdown."""
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    n = len(df)
    if n == 0:
        return f"# {title}\n\nNo student records matched the selected filters."

    at_risk = int((df["Risk_Level"] == "At Risk").sum())
    avg_p = int((df["Risk_Level"] == "Average Performer").sum())
    high_p = int((df["Risk_Level"] == "High Performer").sum())
    declining = int(df["Is_Declining_Activity"].sum()) if "Is_Declining_Activity" in df else 0

    lines = [
        f"# {title}",
        f"**Generated:** {date_str}",
        "**Data Notice:** Generated from EduPredict synthetic/demo cohort records.",
    ]
    if filters_note:
        lines.append(f"**Filters:** {filters_note}")
    lines += [
        "",
        "## Summary Metrics",
        f"- **Total Students:** {n}",
        f"- **Average Attendance:** {df['Attendance_Rate'].mean():.1f}%",
        f"- **Average Academic Score (Midterm/Quiz):** {df['Academic_Score'].mean():.1f} / 100",
        f"- **Average Weekly Study Hours:** {df['Study_Hours_Per_Week'].mean():.1f} hrs",
        f"- **Students Requiring Attention (At Risk):** {at_risk} ({at_risk / n * 100:.1f}%)",
        f"- **Average Performers:** {avg_p} ({avg_p / n * 100:.1f}%)",
        f"- **High Performers:** {high_p} ({high_p / n * 100:.1f}%)",
        f"- **Declining 12-Week Study Trend:** {declining} ({declining / n * 100:.1f}%)",
        "",
        "## Students Requiring Priority Follow-Up (Top 15 by Risk Indicator)",
    ]

    priority = df[df["Risk_Level"] == "At Risk"].sort_values(
        by="Risk_Indication_Index", ascending=False
    ).head(15)
    if priority.empty:
        lines.append("No students are currently classified as At Risk in this selection.")
    else:
        lines.append("| Student ID | Name | Class | Section | Attendance | Score | Avg Delay |")
        lines.append("|---|---|---|---|---:|---:|---:|")
        for _, r in priority.iterrows():
            lines.append(
                f"| {r['Student_ID']} | {r['Student_Name']} | {r['Class_Name']} | {r['Section']} "
                f"| {r['Attendance_Rate']:.1f}% | {r['Academic_Score']:.1f} | {r['Assignment_Submission_Delay']:+.1f} d |"
            )

    lines += [
        "",
        "---",
        "*Decision-support report only. Indicators should be combined with educator judgment.*",
    ]
    return "\n".join(lines)


def build_institution_summary_html(df: pd.DataFrame, institution_name: str) -> str:
    """Build a print-ready HTML institution summary brief."""
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    n = len(df)
    at_risk = int((df["Risk_Level"] == "At Risk").sum()) if n else 0
    avg_p = int((df["Risk_Level"] == "Average Performer").sum()) if n else 0
    high_p = int((df["Risk_Level"] == "High Performer").sum()) if n else 0
    att_mean = df["Attendance_Rate"].mean() if n else 0.0
    score_mean = df["Academic_Score"].mean() if n else 0.0
    hours_mean = df["Study_Hours_Per_Week"].mean() if n else 0.0

    dept_rows = ""
    if n and "Department" in df.columns:
        grp = df.groupby("Department").agg(
            students=("Student_ID", "count"),
            attendance=("Attendance_Rate", "mean"),
            score=("Academic_Score", "mean"),
            at_risk=("Risk_Level", lambda s: (s == "At Risk").sum()),
        ).reset_index()
        for _, r in grp.iterrows():
            dept_rows += (
                f"<tr><td>{r['Department']}</td><td>{int(r['students'])}</td>"
                f"<td>{r['attendance']:.1f}%</td><td>{r['score']:.1f}</td>"
                f"<td>{int(r['at_risk'])}</td></tr>"
            )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{institution_name} — Institution Summary Report</title>
<style>
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color: #1C3048; background: #EAF4FF; margin: 40px; line-height: 1.5; }}
  .header {{ border-bottom: 2px solid #347DBB; padding-bottom: 16px; margin-bottom: 24px; display: flex; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 24px; color: #1C3048; }}
  h2 {{ font-size: 16px; color: #25649B; margin-top: 28px; border-bottom: 1px solid #D5E4F2; padding-bottom: 6px; }}
  .notice {{ background: #DFEEFC; border: 1px solid #B8D5F0; color: #1D5687; padding: 10px 14px; border-radius: 10px; font-size: 13px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ border: 1px solid #D5E4F2; border-left: 3px solid #347DBB; border-radius: 12px; padding: 14px; background: #F8FBFF; }}
  .kpi .val {{ font-size: 22px; font-weight: 600; color: #1C3048; }}
  .kpi .lbl {{ font-size: 12px; color: #657B93; text-transform: uppercase; letter-spacing: 0.04em; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px; background: #FFFFFF; }}
  th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #E2EBF4; }}
  th {{ background: #DCEBFA; font-weight: 600; color: #1C3048; }}
  .footer {{ margin-top: 40px; border-top: 1px solid #D5E4F2; padding-top: 12px; font-size: 12px; color: #8092A6; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>{institution_name}</h1>
      <div style="color:#657B93; font-size:14px;">EduPredict Institution Summary Report</div>
    </div>
    <div style="text-align:right; font-size:13px; color:#657B93;">
      <div><strong>Generated:</strong> {date_str}</div>
      <div><strong>Total Records:</strong> {n}</div>
    </div>
  </div>
  <div class="notice"><strong>Demo Data Notice:</strong> This summary reflects synthetic/demo student cohort records. Predictions are decision-support indicators, not final judgments.</div>
  <div class="grid">
    <div class="kpi"><div class="lbl">Total Students</div><div class="val">{n}</div></div>
    <div class="kpi"><div class="lbl">Avg Attendance</div><div class="val">{att_mean:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Avg Academic Score</div><div class="val">{score_mean:.1f} / 100</div></div>
    <div class="kpi" style="border-left-color:#A85650;"><div class="lbl">At Risk</div><div class="val" style="color:#A85650;">{at_risk}</div></div>
    <div class="kpi" style="border-left-color:#96743B;"><div class="lbl">Average Performer</div><div class="val" style="color:#96743B;">{avg_p}</div></div>
    <div class="kpi" style="border-left-color:#32704C;"><div class="lbl">High Performer</div><div class="val" style="color:#32704C;">{high_p}</div></div>
  </div>
  <p style="font-size:13.5px; color:#1C3048;">Average weekly study hours across the selected cohort: <strong>{hours_mean:.1f} hrs/week</strong>.</p>
  <h2>Department Comparison</h2>
  <table>
    <thead><tr><th>Department</th><th>Students</th><th>Avg Attendance</th><th>Avg Score</th><th>At Risk</th></tr></thead>
    <tbody>{dept_rows or '<tr><td colspan="5">No department data available.</td></tr>'}</tbody>
  </table>
  <div class="footer">Generated by EduPredict — Explainable Student Performance & Early Warning Platform.</div>
</body>
</html>"""
