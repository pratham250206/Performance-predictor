# EduPredict Testing, Performance & Verification Report (Phase 3)

## 1. Environment Audit

- **OS:** Linux (`x86_64`), 12 CPU cores, 15 GiB RAM, CPU-only PyTorch (`CUDA: False`, `MPS: False`)
- **Python Version:** `3.12.16`
- **Fresh Virtual Environment Verification:** Created `.venv_phase3`, installed CPU PyTorch (`2.16.0+cpu`) + all dependencies from `requirements.txt`, ran `pip check`.
  - **Result:** `No broken requirements found.`
  - Key resolved versions: `streamlit 1.69.0`, `torch 2.16.0+cpu`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `pandas 3.1.2`, `numpy 2.5.5`, `plotly 7.3.0`, `shap 0.54.1`, `lime 0.2.0.1`, `st-gsheets-connection 0.1.0`.
- **Repository & Secret Scan:**
  - `backups/saved_phase1_backup/` exists and contains all 14 Phase 1 model/metadata files (`3.2 MB`).
  - `data/generated/student_performance_50000.csv` (`14 MB`) and `dataset_metadata.json` verified.
  - `experiments/exp_20261227_023454/` verified with all JSON/CSV reports, split indices, saved models, and 16 PNG charts.
  - `.gitignore` confirmed excluding `backups/`, `data/generated/`, `experiments/`, `models/saved/`, `.venv`, `.streamlit/`, `*.pkl`, `*.pt`, and `*.json`.
  - Secret scan across tracked files returned **zero** credentials, API keys, private keys, or personal data files.

---

## 2. Automated Test Suite Results (Fresh `.venv_phase3`)

### `test_runner.py` — **5 / 5 PASSED**
| Test | Status |
|---|---|
| [1/5] Student Data Generation & Feature Engineering | PASS |
| [2/5] Traditional ML Pipeline (7 classifiers; best: XGBoost) | PASS |
| [3/5] Deep Learning Pipeline (MLP & Hybrid CNN-LSTM) | PASS |
| [4/5] Explainable AI Engine (SHAP & LIME) | PASS |
| [5/5] Recommendations & Reports | PASS |

### `tests_phase2.py` — **9 / 9 PASSED**
| Test | Status | Notes |
|---|---|---|
| [1/9] Dataset generation & reproducibility | PASS | Identical output for seed `42`; 0 NaN; 0 duplicates |
| [2/9] Persisted 50,000-row CSV verification | PASS | `50,000` rows, 0 missing, 0 duplicates |
| [3/9] Feature engineering & label validity | PASS | Max SES class-rate gap = `0.0082` |
| [4/9] Shared stratified split & zero overlap | PASS | Zero index overlap across train/val/test |
| [5/9] Strict DL preprocessing | PASS | Raises `ValueError` when `preprocessor=None` on val; `Risk_Indication_Index` excluded |
| [6/9] ML pipeline feature exclusion & metrics | PASS | All 7 models; required metrics present; `Risk_Indication_Index` excluded |
| [7/9] DL checkpoint separation | PASS | Distinct checkpoint files & sizes for MLP vs Hybrid CNN-LSTM |
| [8/9] Saved artifacts, consistency, SHAP/LIME & Bulk CSV | PASS | Deterministic prediction (`High Performer 97.7%`, `exp_20261227_023454`); fitted `seq_scaler` used |
| [9/9] Streamlit 10-page regression via `AppTest` | PASS | All 10 pages rendered with zero exceptions |

---

## 3. End-to-End Dashboard, Input Validation & Integrity Checks

Verified via Streamlit `AppTest` and service-level checks inside `.venv_phase3`:

- **All 10 pages load without exceptions:** `overview`, `students`, `assessment`, `classes`, `early_warning`, `bulk_assessment`, `recommendations`, `analytics_reports`, `model_insights`, `settings`.
- **Zero training on startup or navigation:** SHA/mtime snapshot of every file under `models/saved/` was **unchanged** after starting the app and visiting all 10 pages.
- **Model Insights integrity:** Confirmed rendered page displays exact `exp_20261227_023454` experiment ID, Hybrid CNN-LSTM Macro F1 `73.83%`, and XGBoost Macro F1 `73.77%`.
- **Preprocessor & scaler alignment:** Confirmed `dl_seq_scaler.pkl` `mean`/`std` match `experiments/exp_20261227_023454/experiment_report.json` exactly (`atol=1e-6`), and `Risk_Indication_Index` is excluded from `ml_pipeline.feature_names`.
- **Invalid input handling:**
  - Blank `Student ID` in Individual Assessment produces clear error (`Student ID is required.`) and does not trigger prediction.
  - Incomplete Bulk CSV produces readable message listing exact missing columns (`Missing columns: Gender, Age, ...`).
- **Missing artifact behavior:** Pointing `MODELS_DIR` to an empty temporary directory returns `status_label = 'Not Initialized'` and raises a clear `RuntimeError` on `predict_single_student()` instead of crashing.

---

## 4. Performance & Memory Benchmarks (Measured on 12-Core CPU, `.venv_phase3`)

| Benchmark | Measured Value |
|---|---|
| Cold `AppTest` startup + Overview render (no training) | `3.20 s` |
| Initial RSS (Python + Streamlit + imports) | `339.0 MB` |
| RSS after Overview load (no model unpickling yet) | `544.1 MB` |
| `load_model_bundle()` (loads all 9 models + 50k CSV ref) | `0.67 s` |
| **Peak RSS after loading all 9 models** | **`2,077.3 MB`** *(final peak `2,156.2 MB`)* |
| Warm page navigation times | `0.026 s` (`settings`) – `0.606 s` (`early_warning`); `2.607 s` first visit to `assessment` (triggers model bundle load) |
| Single prediction + LIME (end-to-end) | `1,137.1 ms` |
| Bulk CSV batch inference (100 rows / 500 rows) | `22.3 ms` / `37.2 ms` |

### Per-Model Pure Inference Latency (1 student, mean of 10 runs after warmup)
| Model | Latency | Predicted Class Index (declining test student) |
|---|---:|---:|
| Dense MLP (PyTorch) | `0.07 ms` | `0` (`At Risk`) |
| Decision Tree | `0.17 ms` | `0` (`At Risk`) |
| Gradient Boosting (XGBoost) | `0.35 ms` | `0` (`At Risk`) |
| Logistic Regression | `0.52 ms` | `0` (`At Risk`) |
| Hybrid CNN-LSTM (PyTorch) | `0.65 ms` | `0` (`At Risk`) |
| Naive Bayes | `1.05 ms` | `0` (`At Risk`) |
| Support Vector Machine | `1.42 ms` | `0` (`At Risk`) |
| K-Nearest Neighbors | `4.11 ms` | `0` (`At Risk`) |
| Random Forest | `21.18 ms` | `0` (`At Risk`) |

All 9 models agreed on `At Risk` (`0`) for the synthetic declining-engagement test profile.

---

## 5. Deployment-Readiness Findings & Known Issues

1. **High Memory Footprint (`~2.1 GB` Peak RSS) — Important for Free-Tier Hosting:**
   - `models/saved/random_forest.pkl` alone is **302 MB** on disk (300 trees, `max_depth=18`, `min_samples_leaf=1` trained on 40,000 rows). Loading all 9 models simultaneously plus the 50k CSV reference consumes ~2.1 GB RSS, which exceeds free-tier 1 GB RAM limits (e.g., Streamlit Community Cloud free tier).
   - **Recommended future optimization (outside Phase 3 freeze):** Lazy-load ML models on demand or only serve the selected best model (`Hybrid CNN-LSTM`, 185 KB) + explainer model (`XGBoost`, 9.2 MB), and persist a small 2,000-row `.npy` SHAP background sample instead of loading the 14 MB CSV.
2. **Legacy Leftover Artifacts in `models/saved/`:**
   - `models/saved/best_model_weights.pt` (Phase 1 backup leftover) and `models/saved/hybridcnnlstm/best_model.pt` (created when `test_runner.py` invokes `train_dl_model` with its default checkpoint path) exist locally and are harmless/gitignored.
3. **Minor Non-Breaking Warnings:**
   - `sklearn 1.10` logs a `FutureWarning` that `LogisticRegression(C=...)` will prefer `alpha=1/C` in `sklearn 1.14`.
   - `streamlit.testing.v1.AppTest` emits standard bare-mode `ScriptRunContext` warnings in CLI runs (not present under `streamlit run`).
4. **Live Browser Screenshots Not Automated in This Environment:**
   - No `chrome_devtools` MCP server, Chrome/Chromium binary, or Playwright package is installed in this environment, and headless Firefox cannot initialize inside the sandbox (`ENOSYS` user namespace restriction). Screenshots were **not fabricated** — see `docs/screenshots/README.md` for manual local capture instructions.

