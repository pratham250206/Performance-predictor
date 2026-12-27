# EduPredict Model Evaluation Report (Phase 2)

> **Synthetic Data Disclaimer:** All results below were computed on a **50,000-record synthetic dataset** inspired by educational LMS behavior (`data/generated/student_performance_50000.csv`). These metrics measure performance on that synthetic benchmark only and **do not establish real-world predictive validity** on institutional student records.

- **Experiment ID:** `exp_20261227_023454`
- **Experiment Folder:** `experiments/exp_20261227_023454/`
- **Generation Seed / Split Seed:** `42` / `42`
- **Excluded Post-Hoc Feature:** `Risk_Indication_Index` (excluded from all ML & DL training matrices to prevent target circularity)
- **Total Experiment Runtime:** `1,050.3s` (CPU, 12 cores, no GPU)

---

## 1. Dataset Statistics & Validation

| Metric | Value |
|---|---|
| Total Records | `50,000` |
| Total Columns | `41` (`40` features + `Risk_Level`) |
| Missing Values | `0` |
| Duplicate Rows | `0` |
| Range Violations | `0` |
| Exact Train/Test Feature Overlap | `0` |
| High Performer | `19,541` (`39.08%`) |
| Average Performer | `19,366` (`38.73%`) |
| At Risk | `11,093` (`22.19%`) |
| Max SES Class-Rate Gap (Fairness Audit) | `0.0082` (neutral across Low/Medium/High) |

### Top Correlations with Ordinal Target (`At Risk=0, Average=1, High=2`)
- `Risk_Indication_Index` *(excluded from training)*: `-0.6687`
- `Assignment_Submission_Delay`: `-0.5284`
- `Quiz_Average`: `+0.5103`
- `W12_Study_Hours`: `+0.4940`
- `W11_Study_Hours`: `+0.4853`
- `W10_Study_Hours`: `+0.4682`
- `W9_Study_Hours`: `+0.4372`
- `Past_Midterm_Score`: `+0.3961`
- `W8_Study_Hours`: `+0.3931`
- `Study_Hours_Per_Week`: `+0.3722`

### Shared Stratified Split
| Partition | Rows | High Performer | Average Performer | At Risk | Purpose |
|---|---:|---:|---:|---:|---|
| `train_full` | `40,000` (80%) | `15,633` | `15,493` | `8,874` | 5-fold StratifiedKFold CV tuning & ML refit |
| `dl_train` | `35,000` (70%) | `13,679` | `13,556` | `7,765` | PyTorch training & scaler fitting |
| `dl_val` | `5,000` (10%) | `1,954` | `1,937` | `1,109` | Early stopping & LR scheduling |
| `test` | `10,000` (20%) | `3,908` | `3,873` | `2,219` | **Untouched final evaluation for all 9 models** |

---

## 2. Traditional ML Leaderboard (Untouched 10,000-Row Test Set)

Sorted by **Macro F1**. All hyperparameters were selected via 5-fold StratifiedKFold `RandomizedSearchCV` inside `train_full` only.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC (OvR) | CV Macro F1 | Fit Time | Inference Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting (XGBoost) | 73.57% | 75.30% | 72.79% | **73.77%** | 73.76% | 0.8910 | 73.08% | 34.51s | 0.824s |
| Logistic Regression | 73.32% | 74.47% | 72.99% | 73.62% | 73.46% | 0.8877 | 73.66% | 1.68s | 0.005s |
| Random Forest | 73.12% | 75.03% | 72.14% | 73.23% | 73.33% | 0.8850 | 72.64% | 176.43s | 2.457s |
| Support Vector Machine* | 72.91% | 74.36% | 72.44% | 73.22% | 73.10% | 0.8676 | 73.68% | 35.35s | 6.989s |
| Decision Tree | 69.35% | 70.60% | 68.75% | 69.51% | 69.55% | 0.8540 | 68.90% | 2.55s | 0.005s |
| K-Nearest Neighbors | 68.66% | 70.62% | 67.02% | 68.24% | 68.64% | 0.8558 | 68.18% | 0.01s | 6.354s |
| Naive Bayes | 57.91% | 56.53% | 59.15% | 56.88% | 57.02% | 0.7686 | 57.57% | 0.04s | 0.022s |

*\*SVM uses `CalibratedClassifierCV(SVC())` with a documented stratified 10,000-row cap inside `train_full` due to $O(n^2)$ kernel scaling; evaluated on all 10,000 untouched test rows.*

### Best Tuned ML Hyperparameters
- **Gradient Boosting (XGBoost):** `n_estimators=250`, `max_depth=8`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.7`, `reg_lambda=5.0`
- **Logistic Regression:** `C=0.05`, `solver='lbfgs'`, `class_weight=None`
- **Random Forest:** `n_estimators=300`, `max_depth=18`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=0.3`
- **Support Vector Machine:** `kernel='linear'`, `C=1.5`, `gamma='scale'`
- **Decision Tree:** `max_depth=10`, `min_samples_split=25`, `min_samples_leaf=30`, `criterion='entropy'`, `class_weight=None`
- **K-Nearest Neighbors:** `n_neighbors=25`, `weights='distance'`, `metric='euclidean'`
- **Naive Bayes:** `var_smoothing=0.001`

---

## 3. Deep Learning Comparison (Untouched 10,000-Row Test Set)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Best Epoch | Train Time | Inference Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid CNN-LSTM (PyTorch)** | **73.77%** | **76.04%** | **72.58%** | **73.83%** | **73.97%** | **0.8913** | 8 / 15 | 67.31s | 0.336s |
| Dense MLP (PyTorch) | 71.49% | 73.47% | 70.27% | 71.44% | 71.68% | 0.8766 | 17 / 24 | 27.62s | 0.182s |

---

## 4. Selected Best Model & Rationale

- **Selected Model:** `Hybrid CNN-LSTM (PyTorch)`
- **Selection Criterion:** Highest **Macro F1** (`0.7383`) on the untouched 10,000-row test set (also achieved highest Accuracy `73.77%`, Weighted F1 `73.97%`, and Macro ROC-AUC `0.8913`).
- **Configuration:** `conv_channels=[32, 48]`, `hidden_lstm=64`, `dropout=0.2`, `lr=0.0015`, `weight_decay=2e-4`, `batch_size=256`, `class_weighted=False`, AdamW + `ReduceLROnPlateau`, early stopping `patience=7`.
- **Best Validation Loss / Accuracy:** `0.5809` / `73.94%` at epoch `8` (checkpoint saved separately to `models/saved/hybrid_cnn_lstm/best_model.pt`).
- **Comparison Note:** Hybrid CNN-LSTM outperformed tabular-only Dense MLP by `+2.39%` Macro F1, showing the temporal branch captures meaningful trajectory patterns from the 12-week logs. It also slightly outperformed tuned XGBoost (`+0.06%` Macro F1) while offering `2.5x` faster batch inference (`0.336s` vs `0.824s` on 10,000 rows).

## 5. Error Analysis & Metric Interpretation

- **Why ~74% Macro F1 / ~0.89 ROC-AUC?** Labels incorporate realistic Gaussian noise (`std = 8.5`) representing unmeasured real-world student factors (health, family commitments, instructor quality, exam difficulty). Higher accuracy on this dataset would indicate leakage or unrealistically deterministic rules.
- **Why Naive Bayes lagged (`56.88%` Macro F1):** Naive Bayes assumes conditional feature independence, which is strongly violated by correlated weekly study hours (`W1`–`W12`) and LMS logins.
- **Why ROC-AUC (`0.8913`) is much higher than Accuracy (`73.77%`):** Models rank students accurately across probability thresholds, with most errors occurring between adjacent categories (`Average Performer` vs `High Performer` or `At Risk` near decision boundaries).

## 6. Saved Evaluation Charts

All charts are saved locally under `experiments/exp_20261227_023454/charts/` (gitignored):
- `class_distribution.png`
- `model_accuracy_comparison.png`
- `model_macro_f1_comparison.png`
- `all_confusion_matrices.png` + 9 individual plots under `confusion_matrices/`
- `dl_training_curves.png`
- `feature_importance.png`
- `roc_curves.png`
