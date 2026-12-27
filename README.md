# EduPredict — Explainable AI Student Performance Prediction & Early Warning Platform

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-2563EB.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16%2Bcpu-EE4C2C.svg)](https://pytorch.org/)
[![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP%20%2F%20LIME-059669.svg)](#explainability-shap--lime)

EduPredict is a modular, production-ready educational analytics and early-warning platform built with Python and Streamlit. It helps teachers, academic coordinators, and administrators monitor attendance, LMS engagement, 12-week learning trajectories, and interpretable student support indicators — powered by a calibrated **Phase 3 Weighted Blend (ML + DL)** production ensemble (`< 5 MB` on disk) and SHAP/LIME explainability.

> **Synthetic-Data & Responsible-Use Disclaimer:** All datasets and training benchmarks in this repository are **100% synthetic** (OULAD-inspired, generated reproducibly with `numpy.random.default_rng`). **Reported test metrics do not establish real-world institutional validity.** Predictions are **decision-support indicators**, never final judgments or dropout labels about any student.

---

## Main Features (10 Dashboard Pages)

1. **Overview Dashboard** — Institutional KPIs, risk/score distributions, 12-week study trends, class comparisons, recent snapshots, priority queue, quick actions, and multi-level filters.
2. **Student Management** — Searchable, sortable, filterable, paginated student roster with privacy-conscious profiles, dual-axis 12-week trends, risk explanations, and automated recommendations.
3. **Individual Assessment** — 4-section form (Student Info, Academic Performance, Learning Engagement, 12-Week Trends) with templates, validation, tooltips, Reset & explicit **Predict Performance** button (never auto-runs on input change), confidence vs actual metrics distinction, LIME explanations (Phase 3 XGBoost), recommendations, and HTML/Markdown downloads.
4. **Classes & Sections** — Side-by-side section comparisons, class KPIs, distributions, weekly study trends, and profile navigation.
5. **Early Warning System** — Dedicated queues for At Risk, Declining Weekly Activity, Low Attendance (<75%), and Delayed Assignments (>1.5 days).
6. **Bulk Assessment** — Uses the **actual Phase 3 Weighted Blend (ML+DL)** on uploaded CSVs, with downloadable template, preview, missing-value report, duplicate warnings, strict validation without silently discarding rows, and formula-safe CSV export.
7. **Recommendations & Interventions** — Student-specific automated recommendations clearly separated from teacher-recorded interventions (honest empty state until a database backend is connected).
8. **Analytics & Reports** — Attendance vs score analysis, 12-week trends, department/class comparisons, Advanced Analytics (correlation heatmap & summary stats), and HTML/Markdown/CSV exports.
9. **Model Insights** — Displays verified **Phase 3 independent 20k test results**, Bayes-optimal ceiling comparison, per-class metrics, confusion matrix, blend weights, calibration temperature (`T = 1.0163`), XGBoost feature importances, on-demand SHAP/LIME, and a clearly separated Historical Phase 2 Benchmark tab. **Never trains on page load.**
10. **Settings** — Institution profile display, academic session preference, functional **Light (Cloud Sky Blue, default) / Dark (Midnight Blue)** theme switcher (also available persistently in the sidebar), data/model status, controlled retraining, and secret-safe Google Sheets status.

---

## Dual Theme System

EduPredict uses one centralized design-token system in [`config/settings.py`](config/settings.py) and [`components/theme.py`](components/theme.py) with no scattered page-level color overrides:

- **Light Mode — Cloud Sky Blue (Default):** `#EAF4FF` canvas, `#F8FBFF` cards, `#DCEBFA` sidebar, `#347DBB` primary accent, `#1C3048` navy typography.
- **Dark Mode — Midnight Blue:** `#080F1B` canvas, `#101C2D` cards, `#0D1929` sidebar, `#60A5FA` primary accent, `#E7F0FC` light typography.
- **Persistent Theme Switcher:** Toggle **Light / Dark** from the sidebar footer (or Settings) without resetting student inputs, filters, class selection, or assessment results.
- **Unified Chart & Status Palette:** High Performer (sage green), Average Performer (muted amber), and At Risk (soft terracotta) stay consistent across KPI cards, tables, Plotly charts, XAI figures, and HTML reports, always paired with readable text labels.

---

## Architecture & Folder Structure

See [docs/architecture.md](docs/architecture.md) for the complete system diagram.

```text
Performance-predictor/
├── app.py                              # Thin entrypoint, shell & 10-page router
├── config/settings.py                  # Design tokens (Light/Dark), labels, templates
├── components/                         # theme.py, layout.py, cards.py, charts.py
├── views/                              # 10 modular Streamlit page modules
├── services/
│   ├── data_service.py                 # Cached demo cohort, filters, GSheets status
│   ├── feature_engineering.py          # Leakage-free Feature Set F (76 cols)
│   ├── model_service.py                # Lazy Phase 3 ensemble loader, single/batch inference & XAI
│   └── report_service.py               # HTML/Markdown briefs & CSV formula escaping
├── data/
│   ├── student_data_generator.py       # 50k synthetic generator (8 archetypes, default_rng)
│   ├── split_utils.py                  # Shared deterministic stratified train/val/test splitter
│   └── demo/
│       ├── edupredict_demo_students.csv     # 36-student validated demo roster
│       └── edupredict_demo_predictions.csv  # Real Phase 3 ensemble predictions
├── models/
│   ├── ml_pipeline.py                  # Leak-free 5-fold CV tuning (7 traditional models)
│   ├── dl_pipeline.py                  # Strict PyTorch preprocessing, MLP & Hybrid CNN-LSTM
│   ├── phase3_architectures.py         # ResidualGatedMLP, BiLSTMAttentionNet, TabSeqTransformer
│   ├── explainers.py                   # SHAP & LIME wrapper
│   └── saved/phase3_ensemble/          # Compact tracked production ensemble (< 5 MB)
├── utils/                              # batch_predictor, recommendations, report_generator, db_logger
├── docs/                               # architecture.md, model_evaluation.md, testing_report.md
├── .env.example                        # Environment configuration template (no secrets)
├── requirements.txt                    # Project dependencies
├── test_runner.py                      # Backend sanity suite (5/5)
├── tests_phase2.py                     # Phase 2 regression suite (9/9)
├── tests_phase3.py                     # Phase 3 ensemble & artifact suite (5/5)
└── tests_production.py                 # Final production QA suite (9/9)
```

*(Large local folders `backups/`, `data/generated/`, `experiments/`, `models/saved/*.pkl`, and `.venv/` are gitignored.)*

---

## Technology Stack

- **Web UI:** Streamlit `1.69.0`, Plotly `7.3.0`, custom Light/Dark enterprise CSS
- **ML:** Scikit-learn `1.10.0`, XGBoost `3.5.0`, LightGBM `4.7.0`, CatBoost `1.2.10`, Optuna `5.1.0`
- **DL:** PyTorch `2.16.0+cpu`
- **XAI:** SHAP `0.54.1`, LIME `0.2.0.1`
- **Data:** NumPy `2.5.5`, Pandas `3.1.2`, SciPy `1.18.1`
- **Optional Integration:** `st-gsheets-connection` `0.1.0`

---

## Installation & Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/pratham250206/Performance-predictor.git
cd Performance-predictor

# 2. Create & activate a Python 3.10–3.12 virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install CPU PyTorch + dependencies
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

# 4. Run EduPredict (loads compact Phase 3 ensemble automatically — zero training!)
streamlit run app.py
```

Open `http://localhost:8501`.

*(Optional Google Sheets logging: copy `.env.example` or populate `.streamlit/secrets.toml` under `[connections.gsheets]`. Never commit secrets.)*

---

## Production Model: Phase 3 Weighted Blend (ML + DL)

EduPredict serves a temperature-calibrated (`T = 1.0163`), compact (`< 5 MB`) **Weighted Blend (ML + DL)** trained on **Feature Set F** (76 leakage-free rolling 4-week windows, momentum, volatility, and nonlinear interaction features; `Risk_Indication_Index` strictly excluded).

- **Ensemble Weights** *(tuned via SLSQP strictly on 5,000-row `dl_val`)*:
  - `Logistic Regression`: `52.2%`
  - `BiLSTM + Attention`: `24.1%`
  - `TabSeq Transformer`: `11.2%`
  - `XGBoost`: `10.7%`
  - `Residual Gated MLP`: `1.8%`

### Verified Performance — Fresh Independent 20,000-Row Test Cohort (`seed=202612`)

| Metric | Phase 3 Weighted Blend | Bayes Oracle Ceiling (`σ = 8.5`) |
|---|---:|---:|
| **Accuracy** | **74.50%** *(95% CI: `73.92–75.09%`)* | `74.44%` |
| **Macro Precision** | **76.01%** | `75.97%` |
| **Macro Recall** | **73.96%** | `73.94%` |
| **Macro F1** | **74.79%** *(95% CI: `74.22–75.40%`)* | `74.76%` |
| **Weighted F1** | **74.67%** | `74.62%` |
| **ROC-AUC (OvR Macro)** | **0.8971** *(At Risk: **`0.9458`**, High: **`0.9266`**)* | `0.8979` |
| **Log Loss** | **0.5635** | `0.5604` |
| **Severe Errors (`At Risk` ↔ `High`)** | **26 / 20,000 (`0.13%`)** | — |

**Why not 90%+?** Exact mathematical analysis proves that the frozen Phase 2 dataset injects irreducible Gaussian label noise (`σ = 8.5`) across utility thresholds `[72.0, 91.0]`, placing `66.4%` of students within 1σ of a boundary (`R²` signal share = `78.1%`). Reaching 90%+ would require reducing noise to `σ ≤ 3.0` — which we strictly refused to do. The production ensemble captures virtually **100% of the mathematically learnable signal** without overfitting or leakage.

See [docs/model_evaluation.md](docs/model_evaluation.md) for full 20-model leaderboards and historical Phase 2 comparisons.

---

## Demonstration CSV & Bulk Assessment

Upload [data/demo/edupredict_demo_students.csv](data/demo/edupredict_demo_students.csv) directly on the **Bulk Assessment** page (`36` unique students, zero missing values, all required columns, realistic 12-week trajectories).

Actual Phase 3 ensemble inference distribution (saved in [data/demo/edupredict_demo_predictions.csv](data/demo/edupredict_demo_predictions.csv)):
- **High Performer:** `15` students
- **At Risk:** `12` students
- **Average Performer:** `9` students

Required CSV columns: `Student_Name`, `Gender`, `Age`, `Attendance_Rate`, `Past_Midterm_Score`, `Quiz_Average`, `Study_Hours_Per_Week`, `LMS_Logins`, `Assignment_Submission_Delay` (optional: `Forum_Posts`, `Resource_Access_Frequency`, `Parental_Education`, `Socioeconomic_Status`, `W1_Study_Hours`–`W12_Study_Hours`).

---

## Explainability (SHAP & LIME)

- Global **SHAP** and local **LIME** explanations run directly against the actual **Phase 3 `XGBoost` ensemble member** using its matched `Feature Set F` preprocessor and persisted `xai_background.npy` (`324 KB`).
- Attributions indicate **statistical associations learned by the model**, not causal effects on student learning.

---

## Before-and-After Performance Optimization

Removing eager loading of the 302 MB legacy Random Forest and 14 MB CSV ref (replacing them with lazy-loaded Phase 3 ensemble artifacts + compact `.npy` XAI background) yielded major speed and memory gains:

| Metric | Before | After | Improvement |
|---|---:|---:|---:|
| Cold `AppTest` startup + Overview | `6.07 s` | **`3.63 s`** | **`−40%`** |
| Overview RSS | `546.4 MB` | **`410.3 MB`** | **`−25%` (`−136 MB`)** |
| Peak RSS after loading production ensemble | `1,407.1 MB` *(Phase 2: `2,077 MB`)* | **`708.9 MB`** | **`−50%` (`−698 MB`)** |
| Final Peak RSS (with XAI/LIME) | `1,499.7 MB` *(Phase 2: `2,156 MB`)* | **`823.3 MB`** | **`−45%` (`−676 MB`)** |
| Production model artifacts on disk | `329 MB` | **`4.7 MB`** | **`−98.6%`** |

---

## Testing

```bash
source .venv/bin/activate
python test_runner.py         # 5/5 Backend sanity checks
python tests_phase2.py        # 9/9 Phase 2 integrity & rollback checks
python tests_phase3.py        # 5/5 Phase 3 ensemble & determinism checks
python tests_production.py    # 9/9 Production QA (single/batch parity, XAI, demo CSV, 10 pages)
```

See [docs/testing_report.md](docs/testing_report.md) for detailed results.

---

## Deployment (Streamlit Community Cloud)

Because `models/saved/phase3_ensemble/` (`4.7 MB`) is tracked directly in Git and peak RSS is **`~823 MB`** (under the 1 GB free-tier ceiling), EduPredict deploys cleanly with zero startup training:

1. Connect `https://github.com/pratham250206/Performance-predictor` to Streamlit Community Cloud.
2. Set **Branch:** `main` · **Main file path:** `app.py` · **Python version:** `3.12`.
3. Deploy (optionally add `[connections.gsheets]` secrets in Streamlit Cloud settings).

---

## Known Limitations

- **Synthetic data only:** Must be re-validated on real, consented institutional records before live academic decisions.
- **No persistent database:** Student directory rosters are synthetic demo views; teacher-recorded interventions show an honest empty state until a database backend is connected.
- **Rollback safety:** Phase 1 & Phase 2 backups are preserved locally under `backups/saved_phase1_backup/` and `backups/saved_phase2_backup/`.
- **IDE interpreter note:** Point your IDE Python interpreter to `.venv/bin/python` (do not reference deleted temporary `.venv_phase3`).
