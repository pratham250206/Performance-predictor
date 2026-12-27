# EduPredict System Architecture

## 1. High-Level Overview

EduPredict is a modular, Streamlit-based Explainable AI (XAI) platform for student performance prediction and early-warning decision support. It separates **presentation**, **service orchestration**, **machine learning / deep learning pipelines**, **synthetic data generation**, and **reporting utilities** into distinct layers so backend models can evolve independently of the UI.

```text
+-----------------------------------------------------------------------+
|                         Streamlit Presentation Layer                  |
|  app.py (router, shell) -> views/ (10 modular pages)                  |
|  components/ (theme CSS, layout shell, KPI cards, Plotly charts)      |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                            Service Layer                              |
|  services/data_service.py    - Cached cohort, filters, GSheets status |
|  services/model_service.py   - Artifact loading, inference, XAI cache |
|  services/report_service.py  - HTML/Markdown briefs, CSV sanitization |
+-----------------+---------------------------------+-------------------+
                  |                                 |
                  v                                 v
+---------------------------------+ +-----------------------------------+
|      Data & Split Layer         | |       ML / DL / XAI Layer         |
|  data/student_data_generator.py | |  models/ml_pipeline.py (7 models) |
|  data/split_utils.py            | |  models/dl_pipeline.py (MLP +     |
|  data/generated/ (local CSV)    | |    Hybrid 1D-CNN + LSTM)          |
|                                 | |  models/explainers.py (SHAP/LIME) |
+---------------------------------+ +-----------------------------------+
                  |                                 |
                  +----------------+----------------+
                                   v
+-----------------------------------------------------------------------+
|                          Utility & Artifact Layer                     |
|  utils/batch_predictor.py  utils/recommendations.py                   |
|  utils/report_generator.py utils/db_logger.py                         |
|  models/saved/             experiments/exp_YYYYMMDD_HHMMSS/           |
+-----------------------------------------------------------------------+
```

## 2. Directory Responsibilities

| Directory / File | Responsibility |
|---|---|
| `app.py` | Entrypoint: page config, Light/Dark theme injection, cached cohort load, disk artifact status check, sidebar/header shell, and page routing. **Never triggers model training.** |
| `config/settings.py` | Central constants, Light/Dark design tokens, page registry (10 pages), plain-language feature labels, metric definitions, and assessment templates. |
| `components/` | Reusable UI primitives: `theme.py` (CSS + Plotly restyling), `layout.py` (sidebar, top header, notifications, controlled model-init panel), `cards.py` (KPI cards, pills, banners, probability bars, empty states), `charts.py` (all Plotly visualizations + SHAP/LIME restyler). |
| `views/` | 10 modular page modules (`overview.py`, `students.py`, `assessment.py`, `classes.py`, `early_warning.py`, `bulk_assessment.py`, `recommendations.py`, `analytics_reports.py`, `model_insights.py`, `settings.py`). Placed in `views/` rather than `pages/` to avoid duplicate Streamlit auto-navigation. |
| `services/data_service.py` | `@st.cache_data` loader for the demo cohort directory (attaches deterministic display metadata without altering ML feature columns), filtering helpers, rule-based indicators, and secret-safe Google Sheets configuration status. |
| `services/model_service.py` | Inspects/loads saved artifacts from `models/saved/` via `@st.cache_resource`, enforces exact training-time preprocessors and `dl_seq_scaler.pkl`, resolves isolated DL checkpoints (`mlp/best_model.pt`, `hybrid_cnn_lstm/best_model.pt`), caches XAI explainers, and runs unified single-student inference + `RecommendationEngine`. |
| `services/report_service.py` | Wraps `AcademicReportGenerator`, builds HTML institution summaries and Markdown class briefs, and escapes spreadsheet formulas (`=`, `+`, `-`, `@`) on CSV export. |
| `data/student_data_generator.py` | Isolated `numpy.random.default_rng` generator creating 50,000 OULAD-inspired records across 8 behavioral archetypes, engineering 4 features, and assigning nonlinear stochastic labels without reading engineered features or socioeconomic bias. |
| `data/split_utils.py` | Deterministic stratified split generator shared across ML and DL (`80%` train_full / `20%` untouched test; `70%` dl_train / `10%` dl_val carved strictly inside `train_full`) with zero-overlap assertions. |
| `models/ml_pipeline.py` | Leak-free `sklearn.pipeline.Pipeline` + 5-fold `StratifiedKFold` `RandomizedSearchCV` across 7 classifiers. Excludes post-hoc `Risk_Indication_Index`. |
| `models/dl_pipeline.py` | Strict `StudentDataset` (refuses to fit on val/test), training-only per-channel sequence standardization, `MLPClassifier`, `HybridCNNLSTM`, AdamW, `ReduceLROnPlateau`, early stopping, and isolated checkpoint saving. |
| `models/explainers.py` | `XAIExplainer` wrapping SHAP (`TreeExplainer`, fallback `KernelExplainer`) and LIME (`LimeTabularExplainer`). |
| `utils/` | Preserved utilities: `batch_predictor.py` (CSV template, validation, batch inference with optional `seq_scaler`), `recommendations.py` (pedagogical advisor), `report_generator.py` (HTML/Markdown brief compiler), `db_logger.py` (optional Google Sheets logger). |
| `run_experiment.py` | Standalone, reproducible Phase 2 experiment runner that creates versioned `experiments/<exp_id>/` bundles and promotes artifacts to `models/saved/`. |
| `tests_phase2.py` / `test_runner.py` | Automated backend, integrity, preprocessing, checkpoint, prediction, and Streamlit 10-page regression suites. |

## 3. Data & Leakage-Prevention Flow

1. **Raw & Temporal Generation (`seed=42`):** Produces 50,000 records with demographic, academic, LMS, and 12-week temporal columns (`W1`–`W12` study hours and LMS logins).
2. **Feature Engineering:** Computes `LMS_Efficiency_Score`, `Consistency_Index`, `LMS_Engagement_Rate`, and `Risk_Indication_Index`.
3. **Target Assignment:** Driven by nonlinear combinations of **raw** academic, attendance, LMS, and 12-week momentum variables plus Gaussian noise (`std=8.5`). Never reads engineered features or strong SES penalties.
4. **Post-Hoc Feature Exclusion:** `Risk_Indication_Index` is kept in CSV/dashboard analytics for educators, but **excluded** from ML and DL training (`POST_HOC_FEATURES = ["Risk_Indication_Index"]`).
5. **Shared Stratified Split:** Identical `test_idx` (10,000 rows) is held untouched across all 9 models.
6. **Training-Only Preprocessing:**
   - **ML:** `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) lives inside each `sklearn.pipeline.Pipeline` fold during CV.
   - **DL:** Tabular `ColumnTransformer` and sequence `(mean, std)` are fitted strictly on `dl_train_idx` (35,000 rows) and reused identically on `dl_val_idx` (5,000 rows), `test_idx` (10,000 rows), and live inference via `dl_preprocessor.pkl` and `dl_seq_scaler.pkl`.

## 4. Deep Learning Model Architecture

### Hybrid 1D-CNN + LSTM (`HybridCNNLSTM`)
- **Sequence Branch:** `(B, 12, 2)` → permute `(B, 2, 12)` → `Conv1d(2→32, k=3, p=1)` + `BatchNorm1d` + `ReLU` → `Conv1d(32→48, k=3, p=1)` + `BatchNorm1d` + `ReLU` → `MaxPool1d(2)` → `(B, 6, 48)` → `LSTM(48→64)` → final hidden state `(B, 64)`.
- **Tabular Branch:** `Linear(tab_dim→64)` + `BatchNorm1d` + `ReLU` + `Dropout(0.2)` → `Linear(64→48)` + `ReLU`.
- **Fusion Head:** Concat `(B, 112)` → `Linear(112→48)` + `ReLU` + `Dropout(0.2)` → `Linear(48→3)`.

### Dense MLP Baseline (`MLPClassifier`)
- Tabular-only baseline: `Linear(tab_dim→128)` + `BatchNorm1d` + `ReLU` + `Dropout(0.25)` → `Linear(128→64)` + `BatchNorm1d` + `ReLU` + `Dropout(0.15)` → `Linear(64→3)`.

## 5. Artifact Persistence & Lifecycle

- **Training is decoupled from serving:** Running `streamlit run app.py` never trains models.
- **Versioned experiments:** `experiments/exp_20261227_023454/` preserves dataset metadata, split indices, leaderboard CSV, JSON metrics, hyperparameters, DL curves, saved models, and 16 PNG charts.
- **Active serving directory:** `models/saved/` holds promoted ML pickles, isolated DL checkpoints (`mlp/best_model.pt`, `hybrid_cnn_lstm/best_model.pt`), `dl_preprocessor.pkl`, `dl_seq_scaler.pkl`, and `ui_metadata.json`.
- **Graceful degradation:** Missing Google Sheets credentials or missing `models/saved/` artifacts never crash the dashboard; Cohort/Analytics pages remain usable and prediction pages show a controlled initialization panel.
