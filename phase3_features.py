"""
Phase 3 Feature Engineering & Selection Study (leakage-free).

Always excludes Risk_Indication_Index and Risk_Level.
Never touches the fresh independent test cohort (seed=202612).
"""

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.split_utils import LABEL_MAPPING, create_shared_split
from data.student_data_generator import (
    POST_HOC_FEATURES,
    WEEKLY_HOURS_COLS,
    WEEKLY_LOGINS_COLS,
)

CAT_COLS = ["Gender", "Parental_Education", "Socioeconomic_Status"]
OUT_DIR = "experiments/phase3_advanced_optimization/feature_selection"


def build_feature_set_f(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-grounded temporal, rolling, momentum, volatility, and nonlinear
    interaction features strictly from raw observable columns (NO Risk_Indication_Index,
    NO target leakage, safe for single-student & batch inference).
    """
    work = df.copy()
    drop_cols = [c for c in ["Risk_Level", *POST_HOC_FEATURES] if c in work.columns]
    X = work.drop(columns=drop_cols)

    # Raw 12-week matrices
    w_h = X[WEEKLY_HOURS_COLS].to_numpy(dtype=np.float64)
    w_l = X[WEEKLY_LOGINS_COLS].to_numpy(dtype=np.float64)

    # Rolling 4-week windows (early W1-4, mid W5-8, late W9-12)
    h_early = w_h[:, :4].mean(axis=1)
    h_mid = w_h[:, 4:8].mean(axis=1)
    h_late = w_h[:, 8:].mean(axis=1)
    l_early = w_l[:, :4].mean(axis=1)
    l_mid = w_l[:, 4:8].mean(axis=1)
    l_late = w_l[:, 8:].mean(axis=1)

    X["H_Early_4W"] = h_early
    X["H_Mid_4W"] = h_mid
    X["H_Late_4W"] = h_late
    X["L_Early_4W"] = l_early
    X["L_Mid_4W"] = l_mid
    X["L_Late_4W"] = l_late

    # Normalized momentum & window shifts
    X["H_Momentum_Norm"] = (h_late - h_early) / (h_early + h_late + 2.0)
    X["L_Momentum_Norm"] = (l_late - l_early) / (l_early + l_late + 1.5)
    X["H_Late_Minus_Mid"] = h_late - h_mid
    X["L_Late_Minus_Mid"] = l_late - l_mid
    X["H_Ratio_Late_Early"] = (h_late + 0.5) / (h_early + 0.5)
    X["L_Ratio_Late_Early"] = (l_late + 0.5) / (l_early + 0.5)

    # Week-over-week slopes & volatility
    t = np.arange(12, dtype=np.float64)
    tc = t - t.mean()
    denom = float(tc @ tc)
    X["H_Linear_Slope"] = (w_h @ tc) / denom
    X["L_Linear_Slope"] = (w_l @ tc) / denom
    X["H_Std_12W"] = w_h.std(axis=1)
    X["L_Std_12W"] = w_l.std(axis=1)
    X["H_CV_12W"] = w_h.std(axis=1) / (w_h.mean(axis=1) + 1.0)
    X["L_CV_12W"] = w_l.std(axis=1) / (w_l.mean(axis=1) + 1.0)
    X["H_WoW_Diff_Mean"] = np.diff(w_h, axis=1).mean(axis=1)
    X["H_WoW_Diff_Std"] = np.diff(w_h, axis=1).std(axis=1)
    X["L_WoW_Diff_Mean"] = np.diff(w_l, axis=1).mean(axis=1)
    X["H_Min_12W"] = w_h.min(axis=1)
    X["H_Max_12W"] = w_h.max(axis=1)
    X["H_Range_12W"] = w_h.max(axis=1) - w_h.min(axis=1)

    # Nonlinear transforms & academic/behavioral interactions
    att = X["Attendance_Rate"].to_numpy(dtype=np.float64)
    mid = X["Past_Midterm_Score"].to_numpy(dtype=np.float64)
    quiz = X["Quiz_Average"].to_numpy(dtype=np.float64)
    hours = X["Study_Hours_Per_Week"].to_numpy(dtype=np.float64)
    logins = X["LMS_Logins"].to_numpy(dtype=np.float64)
    forum = X["Forum_Posts"].to_numpy(dtype=np.float64)
    delay = X["Assignment_Submission_Delay"].to_numpy(dtype=np.float64)

    X["Log_Study_Hours"] = np.log1p(np.maximum(0.0, hours))
    X["Log_LMS_Logins"] = np.log1p(np.maximum(0.0, logins) / 10.0)
    X["Log_Forum_Posts"] = np.log1p(np.maximum(0.0, forum))
    X["Attendance_Pow"] = (att / 100.0) ** 1.35
    X["Att_x_Quiz"] = (att / 100.0) * (quiz / 100.0)
    X["Att_x_Midterm"] = (att / 100.0) * (mid / 100.0)
    X["Quiz_Minus_Midterm"] = quiz - mid
    X["Academic_Mean"] = 0.5 * (quiz + mid)
    X["Delay_Pos"] = np.maximum(0.0, delay)
    X["Delay_Pos_Sq"] = np.maximum(0.0, delay) ** 2
    X["Delay_Neg"] = np.minimum(0.0, delay)
    X["Hours_x_Consistency"] = hours * X["Consistency_Index"].to_numpy(dtype=np.float64)
    X["LMS_Mean_12W"] = w_l.mean(axis=1)

    return X


def _make_pipe(num_cols: List[str], cat_cols: List[str], est):
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ], remainder="drop")),
        ("clf", est),
    ])


def _cv_eval(X: pd.DataFrame, y: np.ndarray, cv, model_type: str = "lr") -> Dict[str, float]:
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    f1s, accs, lls = [], [], []
    for tr, va in cv.split(X, y):
        if model_type == "lr":
            est = LogisticRegression(max_iter=600, C=0.5, random_state=42)
        else:
            est = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        pipe = _make_pipe(num_cols, cat_cols, est)
        pipe.fit(X.iloc[tr], y[tr])
        pr = pipe.predict_proba(X.iloc[va])
        yp = pr.argmax(axis=1)
        f1s.append(f1_score(y[va], yp, average="macro"))
        accs.append((yp == y[va]).mean())
        lls.append(log_loss(y[va], pr))
    return {
        "cv_macro_f1": round(float(np.mean(f1s)), 5),
        "cv_macro_f1_std": round(float(np.std(f1s)), 5),
        "cv_accuracy": round(float(np.mean(accs)), 5),
        "cv_log_loss": round(float(np.mean(lls)), 5),
        "n_features": int(X.shape[1]),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv("data/generated/student_performance_50000.csv")
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=42)
    tr_df = df.iloc[splits["train_full_idx"]].reset_index(drop=True)
    y_tr = tr_df["Risk_Level"].map(LABEL_MAPPING).to_numpy()

    # Use 5-fold CV on train_full (3-fold stratified subsample 24k for ablation speed, final models use full 40k!)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(tr_df), size=20000, replace=False)
    tr_sub = tr_df.iloc[sub_idx].reset_index(drop=True)
    y_sub = y_tr[sub_idx]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    X_base = tr_sub.drop(columns=["Risk_Level", *POST_HOC_FEATURES])
    X_feat_f = build_feature_set_f(tr_sub)
    num_base = [c for c in X_base.columns if c not in CAT_COLS]

    results: Dict[str, Dict] = {}

    # A. All valid original predictive features
    print("[A] All valid original features (39 cols)...", flush=True)
    results["A_original_all"] = {
        "lr": _cv_eval(X_base, y_sub, cv, "lr"),
        "hgb": _cv_eval(X_base, y_sub, cv, "hgb"),
    }

    # B. Mutual Information top 25
    print("[B] Mutual information top 25...", flush=True)
    mi_vals = mutual_info_classif(X_base[num_base], y_sub, random_state=42)
    top_mi = [num_base[i] for i in np.argsort(mi_vals)[::-1][:25]]
    results["B_mutual_info_top25"] = {
        "selected": top_mi,
        "lr": _cv_eval(X_base[top_mi + CAT_COLS], y_sub, cv, "lr"),
        "hgb": _cv_eval(X_base[top_mi + CAT_COLS], y_sub, cv, "hgb"),
    }

    # C. Permutation importance top 20 (fitted on inner split)
    print("[C] Permutation importance top 20...", flush=True)
    hgb_pipe = _make_pipe(num_base, CAT_COLS, HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42))
    hgb_pipe.fit(X_base.iloc[:14000], y_sub[:14000])
    perm = permutation_importance(hgb_pipe, X_base.iloc[14000:], y_sub[14000:], n_repeats=3, random_state=42, scoring="f1_macro")
    perm_order = np.argsort(perm.importances_mean)[::-1]
    top_perm = [X_base.columns[i] for i in perm_order[:20]]
    results["C_permutation_top20"] = {
        "selected": top_perm,
        "lr": _cv_eval(X_base[top_perm], y_sub, cv, "lr"),
        "hgb": _cv_eval(X_base[top_perm], y_sub, cv, "hgb"),
    }

    # D. SHAP importance top 20 (tree explainer on XGBoost subset)
    print("[D] SHAP importance top 20...", flush=True)
    import shap
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, tree_method="hist", random_state=42, n_jobs=4)
    prep = ColumnTransformer([("num", StandardScaler(), num_base), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])
    X_enc = prep.fit_transform(X_base.iloc[:10000])
    feat_names_enc = num_base + list(prep.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
    xgb.fit(X_enc, y_sub[:10000])
    sv = shap.TreeExplainer(xgb).shap_values(X_enc[:400])
    if isinstance(sv, list):
        mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    elif sv.ndim == 3:
        mean_abs = np.abs(sv).mean(axis=(0, 2))
    else:
        mean_abs = np.abs(sv).mean(axis=0)
    raw_shap = {}
    for fn, imp in zip(feat_names_enc, mean_abs):
        if fn in num_base:
            raw_shap[fn] = raw_shap.get(fn, 0.0) + float(imp)
    top_shap = [k for k, _ in sorted(raw_shap.items(), key=lambda kv: kv[1], reverse=True)[:20]]
    results["D_shap_top20"] = {
        "selected": top_shap,
        "lr": _cv_eval(X_base[top_shap], y_sub, cv, "lr"),
        "hgb": _cv_eval(X_base[top_shap], y_sub, cv, "hgb"),
    }

    # E. Reduced non-redundant set (|r| < 0.85 greedy pruning)
    print("[E] Redundancy-pruned set (|r| < 0.85)...", flush=True)
    corr = X_base[num_base].corr().abs()
    keep_nr = []
    mi_order = [num_base[i] for i in np.argsort(mi_vals)[::-1]]
    for c in mi_order:
        if all(corr.loc[c, k] < 0.85 for k in keep_nr):
            keep_nr.append(c)
    results["E_non_redundant"] = {
        "selected": keep_nr,
        "lr": _cv_eval(X_base[keep_nr + CAT_COLS], y_sub, cv, "lr"),
        "hgb": _cv_eval(X_base[keep_nr + CAT_COLS], y_sub, cv, "hgb"),
    }

    # F. Full engineered temporal + nonlinear interactions set
    print("[F] Engineered temporal + nonlinear interactions (76 cols)...", flush=True)
    results["F_engineered_interactions"] = {
        "lr": _cv_eval(X_feat_f, y_sub, cv, "lr"),
        "hgb": _cv_eval(X_feat_f, y_sub, cv, "hgb"),
    }

    # G. Prediction Horizon Study (Week 4, Week 8, Week 12) + Temporal-only vs Tabular-only
    print("[G] Horizon study (W4, W8, W12) & modality ablation...", flush=True)
    static_cols = ["Gender", "Parental_Education", "Socioeconomic_Status", "Age", "Attendance_Rate", "Study_Hours_Per_Week", "Past_Midterm_Score", "Quiz_Average", "LMS_Logins", "Forum_Posts", "Resource_Access_Frequency", "Assignment_Submission_Delay"]
    w4_cols = static_cols + [f"W{i}_Study_Hours" for i in range(1, 5)] + [f"W{i}_LMS_Logins" for i in range(1, 5)]
    w8_cols = static_cols + [f"W{i}_Study_Hours" for i in range(1, 9)] + [f"W{i}_LMS_Logins" for i in range(1, 9)]
    temp_only_cols = WEEKLY_HOURS_COLS + WEEKLY_LOGINS_COLS
    tab_only_cols = [c for c in X_base.columns if c not in temp_only_cols]

    results["G_horizon_week4"] = {"hgb": _cv_eval(X_base[w4_cols], y_sub, cv, "hgb")}
    results["G_horizon_week8"] = {"hgb": _cv_eval(X_base[w8_cols], y_sub, cv, "hgb")}
    results["G_horizon_week12"] = {"hgb": _cv_eval(X_base, y_sub, cv, "hgb")}
    results["G_temporal_only"] = {"hgb": _cv_eval(X_base[temp_only_cols], y_sub, cv, "hgb")}
    results["G_tabular_only"] = {"hgb": _cv_eval(X_base[tab_only_cols], y_sub, cv, "hgb")}

    with open(os.path.join(OUT_DIR, "feature_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== FEATURE ABLATION SUMMARY (5-Fold CV on 20k train subsample) ===")
    for k, v in results.items():
        line = f"  {k:28s}:"
        if "lr" in v:
            line += f"  LR F1={v['lr']['cv_macro_f1']:.4f} (LL={v['lr']['cv_log_loss']:.4f})"
        if "hgb" in v:
            line += f"  HGB F1={v['hgb']['cv_macro_f1']:.4f} (LL={v['hgb']['cv_log_loss']:.4f})"
        print(line)


if __name__ == "__main__":
    main()
