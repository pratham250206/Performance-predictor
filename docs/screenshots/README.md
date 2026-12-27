# Dashboard Screenshots — Manual Capture Checklist

Live browser screenshots could **not** be captured automatically in the Phase 3 verification environment because no `chrome_devtools` MCP server, Chromium/Playwright binary, or sandboxed headless Firefox profile access was available. No placeholder or fabricated images have been added.

To complete visual documentation locally:

1. Start the application:
   ```bash
   source .venv/bin/activate
   streamlit run app.py
   ```
2. Open `http://localhost:8501` in Chrome/Edge/Firefox at a consistent viewport size (recommended: **`1440 × 900`**).
3. Capture and save the following files in this directory (`docs/screenshots/`):
   - `01_overview.png` — Overview Dashboard
   - `02_students.png` — Student Management & Profile View
   - `03_individual_assessment_form.png` — Individual Student Assessment (input form)
   - `04_individual_assessment_result.png` — Complete Student Prediction Workflow Result (after clicking **Predict Performance**)
   - `05_classes_sections.png` — Classes & Sections
   - `06_early_warning.png` — Early Warning System
   - `07_bulk_assessment.png` — Bulk Assessment
   - `08_analytics_reports.png` — Analytics & Reports
   - `09_recommendations.png` — Recommendations & Interventions
   - `10_model_insights.png` — Model Insights (Leaderboard / Confusion Matrix / DL Curves)
   - `11_settings.png` — Settings
