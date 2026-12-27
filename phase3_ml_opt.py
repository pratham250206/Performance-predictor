"""
Phase 3 Extended ML Optimization (11 models, Optuna Bayesian tuning, 5-fold OOF stacking probs).

Models optimized:
1. Logistic Regression (Optuna)
2. LightGBM (Optuna + early stopping)
3. CatBoost (Optuna + early stopping)
4. XGBoost (Optuna + early stopping)
5. HistGradientBoosting (Optuna)
6. Random Forest (Optuna, depth/leaf regularized for generalization & compact footprint)
7. Extra Trees (Optuna)
8. Support Vector Machine (Calibrated LinearSVC on FULL 40k train)
9. Decision Tree (Optuna)
10. K-Nearest Neighbors (Optuna)
11. Gaussian Naive Bayes (Optuna)

Strictly excludes Risk_Indication_Index and never tunes on Phase 2 test or independent cohort!
"""

import json
import os
import pickle
import sys
import time
import warnings
from typing import Any, Dict, Tuple

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es, log_evaluation as lgb_log
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.split_utils import LABEL_MAPPING, create_shared_split
from phase3_features import CAT_COLS, build_feature_set_f

OUT_DIR = "experiments/phase3_advanced_optimization/ml_trials"
MODELS_DIR = "experiments/phase3_advanced_optimization/models/ml"
SEED = 42


def fit_prep(X_tr: pd.DataFrame) -> Tuple[ColumnTransformer, np.ndarray]:
    num_cols = [c for c in X_tr.columns if c not in CAT_COLS]
    cat_cols = [c for c in CAT_COLS if c in X_tr.columns]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], remainder="drop")
    return prep, prep.fit_transform(X_tr).astype(np.float32)


def run_optuna_ml():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv("data/generated/student_performance_50000.csv")
    df_ind = pd.read_csv("experiments/phase3_advanced_optimization/final_evaluation/independent_test_20000.csv")

    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=SEED)
    tr_idx, te_idx = splits["train_full_idx"], splits["test_idx"]
    dl_val_mask = np.isin(tr_idx, splits["dl_val_idx"])

    X_all = build_feature_set_f(df)
    y_all = df["Risk_Level"].map(LABEL_MAPPING).to_numpy()
    X_tr_df, y_tr = X_all.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    X_te_df, y_te = X_all.iloc[te_idx].reset_index(drop=True), y_all[te_idx]

    # Fresh independent cohort (used ONLY for locked final inference after fitting!)
    X_ind_df = build_feature_set_f(df_ind)

    # Fit shared tabular preprocessor STRICTLY on training fold inside CV and full train for final refit
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds5 = list(cv5.split(X_tr_df, y_tr))

    # Precompute fold-transformed arrays once (huge speedup, strictly leak-free!)
    print("Precomputing leak-free 5-fold transformed matrices (Feature Set F)...", flush=True)
    fold_data = []
    for f_tr, f_va in folds5:
        prep_f, X_ft = fit_prep(X_tr_df.iloc[f_tr])
        X_fv = prep_f.transform(X_tr_df.iloc[f_va]).astype(np.float32)
        fold_data.append((f_tr, f_va, X_ft, y_tr[f_tr], X_fv, y_tr[f_va]))

    # Final full-train preprocessor (used for refitting final models & transforming test/independent)
    full_prep, X_tr_full = fit_prep(X_tr_df)
    X_te_full = full_prep.transform(X_te_df).astype(np.float32)
    X_ind_full = full_prep.transform(X_ind_df).astype(np.float32)

    num_cols = [c for c in X_tr_df.columns if c not in CAT_COLS]
    feat_names = num_cols + list(full_prep.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
    with open(os.path.join(MODELS_DIR, "preprocessor_f.pkl"), "wb") as f:
        pickle.dump(full_prep, f)
    with open(os.path.join(MODELS_DIR, "feature_names_f.pkl"), "wb") as f:
        pickle.dump(feat_names, f)

    # Inner single split inside train_full for ultra-fast Optuna screening on heavy models
    inner_tr, inner_va, X_itr, y_itr, X_iva, y_iva = fold_data[0]
    _ = inner_tr, inner_va

    summary: Dict[str, Any] = {}
    oof_store: Dict[str, np.ndarray] = {}
    p2_test_store: Dict[str, np.ndarray] = {}
    ind_test_store: Dict[str, np.ndarray] = {}

    def _finish_model(name: str, builder_fn, best_params: Dict, n_trials: int, tune_time: float, is_boost: str = None):
        """Generate strict 5-fold OOF probs, fit final model on full 40k train, score test cohorts."""
        oof = np.zeros((len(X_tr_df), 3), dtype=np.float32)
        cv_f1s, cv_lls = [], []
        t0 = time.time()
        for _, f_va, X_ft, y_ft, X_fv, y_fv in fold_data:
            clf = builder_fn(best_params)
            if is_boost == "lgb":
                clf.fit(X_ft, y_ft, eval_set=[(X_fv, y_fv)], callbacks=[lgb_es(40, verbose=False), lgb_log(0)])
            elif is_boost == "xgb":
                clf.fit(X_ft, y_ft, eval_set=[(X_fv, y_fv)], verbose=False)
            elif is_boost == "cat":
                clf.fit(X_ft, y_ft, eval_set=(X_fv, y_fv), early_stopping_rounds=40, verbose=False)
            else:
                clf.fit(X_ft, y_ft)
            pr = clf.predict_proba(X_fv)
            oof[f_va] = pr
            cv_f1s.append(f1_score(y_fv, pr.argmax(axis=1), average="macro"))
            cv_lls.append(log_loss(y_fv, pr))
        oof_time = time.time() - t0

        # Refit final model on FULL 40,000 training rows
        t_fit = time.time()
        final_clf = builder_fn(best_params)
        if is_boost == "lgb":
            # Use 10% internal holdout (dl_val inside train_full) strictly for boosting early stopping
            fit_m = ~dl_val_mask
            final_clf.fit(X_tr_full[fit_m], y_tr[fit_m], eval_set=[(X_tr_full[dl_val_mask], y_tr[dl_val_mask])], callbacks=[lgb_es(50, verbose=False), lgb_log(0)])
        elif is_boost == "xgb":
            fit_m = ~dl_val_mask
            final_clf.fit(X_tr_full[fit_m], y_tr[fit_m], eval_set=[(X_tr_full[dl_val_mask], y_tr[dl_val_mask])], verbose=False)
        elif is_boost == "cat":
            fit_m = ~dl_val_mask
            final_clf.fit(X_tr_full[fit_m], y_tr[fit_m], eval_set=(X_tr_full[dl_val_mask], y_tr[dl_val_mask]), early_stopping_rounds=50, verbose=False)
        else:
            final_clf.fit(X_tr_full, y_tr)
        fit_time = time.time() - t_fit

        t_inf = time.time()
        p_ind = final_clf.predict_proba(X_ind_full).astype(np.float32)
        inf_time_ind = time.time() - t_inf
        p_p2 = final_clf.predict_proba(X_te_full).astype(np.float32)

        oof_store[name] = oof
        p2_test_store[name] = p_p2
        ind_test_store[name] = p_ind

        # Persist compact model artifact
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        with open(os.path.join(MODELS_DIR, f"{safe}.pkl"), "wb") as f:
            pickle.dump(final_clf, f)

        # Report OOF & CV metrics strictly (independent test metrics reported in final_evaluation!)
        oof_f1 = float(f1_score(y_tr, oof.argmax(axis=1), average="macro"))
        oof_acc = float(accuracy_score(y_tr, oof.argmax(axis=1)))
        oof_ll = float(log_loss(y_tr, oof))
        summary[name] = {
            "n_trials": int(n_trials),
            "best_params": best_params,
            "cv_macro_f1_mean": float(np.mean(cv_f1s)),
            "cv_macro_f1_std": float(np.std(cv_f1s)),
            "cv_log_loss_mean": float(np.mean(cv_lls)),
            "oof_macro_f1": oof_f1,
            "oof_accuracy": oof_acc,
            "oof_log_loss": oof_ll,
            "tune_time_s": float(tune_time),
            "oof_time_s": float(oof_time),
            "final_fit_time_s": float(fit_time),
            "ind_inference_time_s": float(inf_time_ind),
        }
        print(f"  [{name:28s}] trials={n_trials:3d} | OOF Acc={oof_acc:.4f} MacroF1={oof_f1:.4f} LogLoss={oof_ll:.4f} | fit={fit_time:.1f}s", flush=True)

    # 1. Logistic Regression (Optuna, 30 trials — fast!)
    print("[1/11] Optuna: Logistic Regression...", flush=True)
    ts = time.time()
    def obj_lr(trial):
        alpha = trial.suggest_float("alpha", 0.05, 500.0, log=True)
        cw = trial.suggest_categorical("class_weight", [None, "balanced"])
        clf = LogisticRegression(alpha=alpha, max_iter=500, class_weight=cw, random_state=SEED)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_lr = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_lr.optimize(obj_lr, n_trials=30)
    _finish_model("Logistic Regression", lambda p: LogisticRegression(alpha=p["alpha"], max_iter=600, class_weight=p["class_weight"], random_state=SEED), st_lr.best_params, 30, time.time() - ts)

    # 2. LightGBM (Optuna, 50 trials with early stopping!)
    print("[2/11] Optuna: LightGBM (50 trials)...", flush=True)
    ts = time.time()
    def obj_lgb(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 12, 64),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
        clf = LGBMClassifier(n_estimators=900, subsample_freq=1, random_state=SEED, n_jobs=6, verbose=-1, **p)
        clf.fit(X_itr, y_itr, eval_set=[(X_iva, y_iva)], callbacks=[lgb_es(35, verbose=False), lgb_log(0)])
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_lgb.optimize(obj_lgb, n_trials=50)
    _finish_model("LightGBM", lambda p: LGBMClassifier(n_estimators=1200, subsample_freq=1, random_state=SEED, n_jobs=6, verbose=-1, **p), st_lgb.best_params, 50, time.time() - ts, is_boost="lgb")

    # 3. XGBoost (Optuna, 40 trials with early stopping!)
    print("[3/11] Optuna: XGBoost (40 trials)...", flush=True)
    ts = time.time()
    def obj_xgb(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
        }
        clf = XGBClassifier(n_estimators=900, early_stopping_rounds=35, eval_metric="mlogloss", tree_method="hist", random_state=SEED, n_jobs=6, **p)
        clf.fit(X_itr, y_itr, eval_set=[(X_iva, y_iva)], verbose=False)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_xgb.optimize(obj_xgb, n_trials=40)
    _finish_model("XGBoost", lambda p: XGBClassifier(n_estimators=1200, early_stopping_rounds=45, eval_metric="mlogloss", tree_method="hist", random_state=SEED, n_jobs=6, **p), st_xgb.best_params, 40, time.time() - ts, is_boost="xgb")

    # 4. CatBoost (Optuna, 25 trials with early stopping!)
    print("[4/11] Optuna: CatBoost (25 trials)...", flush=True)
    ts = time.time()
    def obj_cat(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        clf = CatBoostClassifier(iterations=900, loss_function="MultiClass", random_seed=SEED, thread_count=6, verbose=0, **p)
        clf.fit(X_itr, y_itr, eval_set=(X_iva, y_iva), early_stopping_rounds=35, verbose=False)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_cat = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_cat.optimize(obj_cat, n_trials=25)
    _finish_model("CatBoost", lambda p: CatBoostClassifier(iterations=1200, loss_function="MultiClass", random_seed=SEED, thread_count=6, verbose=0, **p), st_cat.best_params, 25, time.time() - ts, is_boost="cat")

    # 5. HistGradientBoosting (Optuna, 30 trials)
    print("[5/11] Optuna: HistGradientBoosting (30 trials)...", flush=True)
    ts = time.time()
    def obj_hgb(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 150),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 15.0),
        }
        clf = HistGradientBoostingClassifier(max_iter=450, early_stopping=True, validation_fraction=0.125, n_iter_no_change=25, random_state=SEED, **p)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_hgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_hgb.optimize(obj_hgb, n_trials=30)
    _finish_model("HistGradientBoosting", lambda p: HistGradientBoostingClassifier(max_iter=600, early_stopping=True, validation_fraction=0.125, n_iter_no_change=30, random_state=SEED, **p), st_hgb.best_params, 30, time.time() - ts)

    # 6. Random Forest (memory-friendly regularization for generalization & compact pickle)
    print("[6/11] Optuna: Random Forest (15 trials)...", flush=True)
    ts = time.time()
    def obj_rf(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 220, step=50),
            "max_depth": trial.suggest_int("max_depth", 10, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 4, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.25, 0.35]),
        }
        clf = RandomForestClassifier(random_state=SEED, n_jobs=6, **p)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_rf = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_rf.optimize(obj_rf, n_trials=15)
    _finish_model("Random Forest", lambda p: RandomForestClassifier(random_state=SEED, n_jobs=6, **p), st_rf.best_params, 15, time.time() - ts)

    # 7. Extra Trees (15 trials)
    print("[7/11] Optuna: Extra Trees (15 trials)...", flush=True)
    ts = time.time()
    def obj_et(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 220, step=50),
            "max_depth": trial.suggest_int("max_depth", 10, 18),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 16),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.35, 0.5]),
        }
        clf = ExtraTreesClassifier(random_state=SEED, n_jobs=6, **p)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_et = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_et.optimize(obj_et, n_trials=15)
    _finish_model("Extra Trees", lambda p: ExtraTreesClassifier(random_state=SEED, n_jobs=6, **p), st_et.best_params, 15, time.time() - ts)

    # 8. SVM (Calibrated LinearSVC on FULL 40k train — zero subsampling!)
    print("[8/11] Optuna: SVM (Calibrated LinearSVC, full 40k)...", flush=True)
    ts = time.time()
    def obj_svm(trial):
        c = trial.suggest_float("C", 0.005, 5.0, log=True)
        clf = CalibratedClassifierCV(LinearSVC(C=c, max_iter=2500, random_state=SEED), cv=3, ensemble=False)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_svm = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_svm.optimize(obj_svm, n_trials=15)
    _finish_model("Support Vector Machine", lambda p: CalibratedClassifierCV(LinearSVC(C=p["C"], max_iter=3000, random_state=SEED), cv=3, ensemble=False), st_svm.best_params, 15, time.time() - ts)

    # 9. Decision Tree (Optuna, 25 trials)
    print("[9/11] Optuna: Decision Tree (25 trials)...", flush=True)
    ts = time.time()
    def obj_dt(trial):
        p = {
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_split": trial.suggest_int("min_samples_split", 10, 100),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        }
        clf = DecisionTreeClassifier(random_state=SEED, **p)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_dt = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_dt.optimize(obj_dt, n_trials=25)
    _finish_model("Decision Tree", lambda p: DecisionTreeClassifier(random_state=SEED, **p), st_dt.best_params, 25, time.time() - ts)

    # 10. KNN (Optuna, 15 trials)
    print("[10/11] Optuna: K-Nearest Neighbors (15 trials)...", flush=True)
    ts = time.time()
    def obj_knn(trial):
        p = {
            "n_neighbors": trial.suggest_int("n_neighbors", 15, 75, step=10),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
        }
        clf = KNeighborsClassifier(n_jobs=6, **p)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_knn = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_knn.optimize(obj_knn, n_trials=15)
    _finish_model("K-Nearest Neighbors", lambda p: KNeighborsClassifier(n_jobs=6, **p), st_knn.best_params, 15, time.time() - ts)

    # 11. Gaussian Naive Bayes (Optuna, 15 trials)
    print("[11/11] Optuna: Gaussian Naive Bayes (15 trials)...", flush=True)
    ts = time.time()
    def obj_nb(trial):
        vs = trial.suggest_float("var_smoothing", 1e-9, 1.0, log=True)
        clf = GaussianNB(var_smoothing=vs)
        clf.fit(X_itr, y_itr)
        return log_loss(y_iva, clf.predict_proba(X_iva))
    st_nb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_nb.optimize(obj_nb, n_trials=15)
    _finish_model("Naive Bayes", lambda p: GaussianNB(var_smoothing=p["var_smoothing"]), st_nb.best_params, 15, time.time() - ts)

    # Save OOF, test, and independent probabilities + JSON summary
    np.savez_compressed(os.path.join(OUT_DIR, "ml_oof_probs.npz"), **oof_store)
    np.savez_compressed(os.path.join(OUT_DIR, "ml_p2_test_probs.npz"), **p2_test_store)
    np.savez_compressed(os.path.join(OUT_DIR, "ml_ind_test_probs.npz"), **ind_test_store)
    with open(os.path.join(OUT_DIR, "ml_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("=== PHASE 3 ML OPTIMIZATION COMPLETE ===")


if __name__ == "__main__":
    run_optuna_ml()
