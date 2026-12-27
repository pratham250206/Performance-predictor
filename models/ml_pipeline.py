"""
Upgraded Traditional Machine Learning Pipeline (Phase 2).

Key fixes & capabilities:
- Excludes post-hoc leakage-prone feature (Risk_Indication_Index) from training inputs.
- Uses shared deterministic stratified train/test splits (never touches test during tuning).
- Wraps ColumnTransformer + estimator inside sklearn Pipeline for leak-free 5-fold StratifiedKFold
  RandomizedSearchCV hyperparameter tuning.
- Evaluates all 7 models on the untouched test partition with full metrics:
  Accuracy, Macro P/R/F1, Weighted P/R/F1, Multiclass ROC-AUC (OvR), per-class report,
  Confusion Matrix, Training Time, Inference Time, and ROC curves.
- Never silently substitutes fabricated scores (returns None when ROC-AUC is unavailable).
- Uses CalibratedClassifierCV(SVC()) instead of deprecated SVC(probability=True).
- Preserves full backward compatibility with existing MLPipeline callers and test_runner.py.
"""

import os
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from data.student_data_generator import POST_HOC_FEATURES

MODEL_FILENAMES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Gradient Boosting (XGBoost)": "gradient_boosting_xgboost.pkl",
    "Support Vector Machine": "support_vector_machine.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "K-Nearest Neighbors": "k-nearest_neighbors.pkl",
}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    train_time: Optional[float] = None,
    inference_time: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute a complete, honest classification evaluation dictionary."""
    class_names = class_names or ["At Risk", "Average Performer", "High Performer"]
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)

    roc_auc: Optional[float] = None
    roc_note: Optional[str] = None
    roc_curves: Dict[str, Dict[str, List[float]]] = {}
    if y_proba is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels))
            for i, cname in enumerate(class_names):
                y_bin = (y_true == i).astype(int)
                if len(np.unique(y_bin)) == 2:
                    fpr, tpr, _ = roc_curve(y_bin, y_proba[:, i])
                    # Downsample curve points for compact JSON storage
                    step = max(1, len(fpr) // 120)
                    roc_curves[cname] = {
                        "fpr": np.round(fpr[::step], 4).tolist() + [1.0],
                        "tpr": np.round(tpr[::step], 4).tolist() + [1.0],
                    }
        except ValueError as exc:
            roc_auc = None
            roc_note = str(exc)
    else:
        roc_note = "Model does not expose predicted probabilities."

    per_class = {
        cname: {
            "Precision": float(report[cname]["precision"]),
            "Recall": float(report[cname]["recall"]),
            "F1-score": float(report[cname]["f1-score"]),
            "Support": int(report[cname]["support"]),
        }
        for cname in class_names
        if cname in report
    }

    return {
        "Accuracy": acc,
        "Precision": float(m_prec),          # Macro alias for backward compatibility
        "Recall": float(m_rec),              # Macro alias
        "F1-score": float(m_f1),             # Macro alias
        "Macro Precision": float(m_prec),
        "Macro Recall": float(m_rec),
        "Macro F1": float(m_f1),
        "Weighted Precision": float(w_prec),
        "Weighted Recall": float(w_rec),
        "Weighted F1": float(w_f1),
        "ROC-AUC": roc_auc,
        "ROC-AUC Note": roc_note,
        "ROC Curves": roc_curves,
        "Confusion Matrix": cm,
        "Per-Class Metrics": per_class,
        "Training Time (s)": float(train_time) if train_time is not None else None,
        "Inference Time (s)": float(inference_time) if inference_time is not None else None,
    }


def _make_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


class MLPipeline:
    """
    Leakage-free ML pipeline for training, tuning (5-fold Stratified CV), evaluating,
    and comparing 7 traditional ML models on student performance prediction.
    """

    def __init__(
        self,
        data: Optional[pd.DataFrame] = None,
        exclude_features: Optional[List[str]] = None,
        random_state: int = 42,
    ):
        self.data = data
        self.random_state = int(random_state)
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.best_params: Dict[str, Dict[str, Any]] = {}
        self.cv_scores: Dict[str, Dict[str, Any]] = {}
        self.preprocessor: Optional[ColumnTransformer] = None
        self.feature_names: List[str] = []

        self.cat_cols = ["Gender", "Parental_Education", "Socioeconomic_Status"]
        self.target_col = "Risk_Level"
        self.exclude_features = list(POST_HOC_FEATURES if exclude_features is None else exclude_features)
        self.input_cols: List[str] = []
        self.num_cols: List[str] = []

        self.label_mapping = {"At Risk": 0, "Average Performer": 1, "High Performer": 2}
        self.inverse_label_mapping = {0: "At Risk", 1: "Average Performer", 2: "High Performer"}
        self.class_names = ["At Risk", "Average Performer", "High Performer"]

    def _get_feature_frame(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        work = df.copy()
        y = work[self.target_col].map(self.label_mapping).to_numpy()
        drop_cols = [self.target_col] + [c for c in self.exclude_features if c in work.columns]
        X = work.drop(columns=drop_cols)
        return X, y

    def preprocess_data(
        self,
        train_idx: Optional[np.ndarray] = None,
        test_idx: Optional[np.ndarray] = None,
        test_size: float = 0.2,
    ):
        """
        Split data reproducibly (or accept shared indices) and fit the ColumnTransformer
        STRICTLY on training data only.
        """
        if self.data is None:
            raise ValueError("No data provided to pipeline.")

        X, y = self._get_feature_frame(self.data)
        self.input_cols = X.columns.tolist()
        self.num_cols = [c for c in self.input_cols if c not in self.cat_cols]
        self.preprocessor = _make_preprocessor(self.num_cols, self.cat_cols)

        if train_idx is not None and test_idx is not None:
            X_train, y_train = X.iloc[train_idx], y[train_idx]
            X_test, y_test = X.iloc[test_idx], y[test_idx]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state, stratify=y
            )

        X_train_proc = self.preprocessor.fit_transform(X_train)
        X_test_proc = self.preprocessor.transform(X_test)

        try:
            ohe = self.preprocessor.named_transformers_["cat"]
            cat_features = list(ohe.get_feature_names_out(self.cat_cols))
            self.feature_names = self.num_cols + cat_features
        except Exception:
            self.feature_names = [f"f{i}" for i in range(X_train_proc.shape[1])]

        return X_train, X_test, X_train_proc, X_test_proc, y_train, y_test

    def _build_model_specs(self) -> Dict[str, Dict[str, Any]]:
        rs = self.random_state
        return {
            "Logistic Regression": {
                "estimator": LogisticRegression(max_iter=1000, random_state=rs),
                "params": {
                    "clf__C": [0.05, 0.2, 1.0, 3.0, 10.0],
                    "clf__solver": ["lbfgs"],
                    "clf__class_weight": [None, "balanced"],
                },
                "n_iter": 8,
            },
            "Decision Tree": {
                "estimator": DecisionTreeClassifier(random_state=rs),
                "params": {
                    "clf__max_depth": [6, 10, 14, 18, None],
                    "clf__min_samples_split": [2, 10, 25, 50],
                    "clf__min_samples_leaf": [1, 5, 15, 30],
                    "clf__criterion": ["gini", "entropy"],
                    "clf__class_weight": [None, "balanced"],
                },
                "n_iter": 14,
            },
            "Random Forest": {
                "estimator": RandomForestClassifier(random_state=rs, n_jobs=1),
                "params": {
                    "clf__n_estimators": [120, 200, 300],
                    "clf__max_depth": [12, 18, 24, None],
                    "clf__min_samples_split": [2, 5, 12],
                    "clf__min_samples_leaf": [1, 2, 5],
                    "clf__max_features": ["sqrt", "log2", 0.3],
                },
                "n_iter": 10,
            },
            "Gradient Boosting (XGBoost)": {
                "estimator": XGBClassifier(
                    random_state=rs,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=1,
                ),
                "params": {
                    "clf__n_estimators": [150, 250, 350],
                    "clf__max_depth": [4, 6, 8],
                    "clf__learning_rate": [0.03, 0.06, 0.1, 0.15],
                    "clf__subsample": [0.75, 0.85, 1.0],
                    "clf__colsample_bytree": [0.7, 0.85, 1.0],
                    "clf__reg_lambda": [1.0, 2.0, 5.0],
                },
                "n_iter": 12,
            },
            "Support Vector Machine": {
                # CalibratedClassifierCV avoids deprecated SVC(probability=True) in sklearn 1.9+
                "estimator": CalibratedClassifierCV(SVC(random_state=rs), cv=3, ensemble=False),
                "params": {
                    "clf__estimator__C": [0.5, 1.5, 4.0, 8.0],
                    "clf__estimator__kernel": ["rbf", "linear"],
                    "clf__estimator__gamma": ["scale", "auto"],
                },
                "n_iter": 6,
            },
            "Naive Bayes": {
                "estimator": GaussianNB(),
                "params": {
                    "clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
                },
                "n_iter": 8,
            },
            "K-Nearest Neighbors": {
                "estimator": KNeighborsClassifier(n_jobs=1),
                "params": {
                    "clf__n_neighbors": [7, 15, 25, 35, 51],
                    "clf__weights": ["uniform", "distance"],
                    "clf__metric": ["euclidean", "manhattan"],
                },
                "n_iter": 8,
            },
        }

    def train_models(self, X_train_proc, X_test_proc, y_train, y_test):
        """
        Backward-compatible baseline trainer operating on pre-transformed arrays
        (used by existing test_runner.py).
        """
        raw_classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=self.random_state),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1),
            "Gradient Boosting (XGBoost)": XGBClassifier(
                n_estimators=100, random_state=self.random_state, eval_metric="mlogloss", tree_method="hist", n_jobs=-1
            ),
            "Support Vector Machine": CalibratedClassifierCV(SVC(random_state=self.random_state), cv=3, ensemble=False),
            "Naive Bayes": GaussianNB(),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=11, n_jobs=-1),
        }

        for name, clf in raw_classifiers.items():
            t0 = time.time()
            clf.fit(X_train_proc, y_train)
            train_time = time.time() - t0

            ti0 = time.time()
            y_pred = clf.predict(X_test_proc)
            y_proba = clf.predict_proba(X_test_proc) if hasattr(clf, "predict_proba") else None
            inf_time = time.time() - ti0

            self.models[name] = clf
            self.metrics[name] = compute_classification_metrics(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                class_names=self.class_names,
                train_time=train_time,
                inference_time=inf_time,
            )

    def tune_and_train_models(
        self,
        X_train_df: pd.DataFrame,
        X_test_df: pd.DataFrame,
        y_train: np.ndarray,
        y_test: np.ndarray,
        cv_folds: int = 5,
        svm_max_train_samples: int = 10000,
        knn_tune_samples: int = 15000,
        rf_xgb_tune_samples: Optional[int] = 20000,
    ) -> None:
        """
        Leak-free hyperparameter tuning using StratifiedKFold CV inside the 80% training split ONLY.
        Each model refits cleanly with its best hyperparameters on training data (documented cap
        only for O(n^2+) SVM), then is evaluated ONCE on the untouched full test set.
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        specs = self._build_model_specs()
        rng = np.random.default_rng(self.random_state)

        def _stratified_cap(X_df: pd.DataFrame, y_arr: np.ndarray, cap: Optional[int]):
            if cap is None or len(X_df) <= cap:
                return X_df, y_arr, len(X_df)
            idx, _ = train_test_split(
                np.arange(len(X_df)),
                train_size=cap,
                random_state=self.random_state,
                stratify=y_arr,
            )
            return X_df.iloc[idx], y_arr[idx], int(cap)

        for name, spec in specs.items():
            print(f"      -> Tuning {name}...", flush=True)
            # Build leak-free sklearn pipeline (preprocessor fits inside each CV fold!)
            pipe = Pipeline([
                ("prep", _make_preprocessor(self.num_cols, self.cat_cols)),
                ("clf", spec["estimator"]),
            ])

            # Compute tuning subset only for expensive estimators; never touches test set
            tune_cap = None
            fit_cap = None
            if name == "Support Vector Machine":
                tune_cap = svm_max_train_samples
                fit_cap = svm_max_train_samples
            elif name == "K-Nearest Neighbors":
                tune_cap = knn_tune_samples
            elif name in ("Random Forest", "Gradient Boosting (XGBoost)"):
                tune_cap = rf_xgb_tune_samples

            X_tune, y_tune, n_tune = _stratified_cap(X_train_df, y_train, tune_cap)

            t_start = time.time()
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=spec["params"],
                n_iter=spec["n_iter"],
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                random_state=self.random_state,
                refit=False,
                error_score="raise",
            )
            search.fit(X_tune, y_tune)
            tune_time = time.time() - t_start

            best_params_full = search.best_params_
            # Extract clean classifier-only hyperparams for reporting
            clean_params = {k.replace("clf__", ""): v for k, v in best_params_full.items()}
            self.best_params[name] = clean_params
            self.cv_scores[name] = {
                "cv_folds": int(cv_folds),
                "cv_tuning_samples": int(n_tune),
                "cv_best_macro_f1": float(search.best_score_),
                "cv_best_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                "tuning_time_s": float(tune_time),
            }

            # Refit best estimator on full training data (or documented SVM cap) using the shared preprocessor
            X_fit, y_fit, n_fit = _stratified_cap(X_train_df, y_train, fit_cap)
            X_fit_proc = self.preprocessor.transform(X_fit)
            X_test_proc = self.preprocessor.transform(X_test_df)

            best_pipe = Pipeline([
                ("prep", _make_preprocessor(self.num_cols, self.cat_cols)),
                ("clf", spec["estimator"]),
            ])
            best_pipe.set_params(**best_params_full)
            clf_best = best_pipe.named_steps["clf"]

            tf0 = time.time()
            clf_best.fit(X_fit_proc, y_fit)
            fit_time = time.time() - tf0

            ti0 = time.time()
            y_pred = clf_best.predict(X_test_proc)
            y_proba = clf_best.predict_proba(X_test_proc) if hasattr(clf_best, "predict_proba") else None
            inf_time = time.time() - ti0

            self.models[name] = clf_best
            metrics = compute_classification_metrics(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                class_names=self.class_names,
                train_time=fit_time,
                inference_time=inf_time,
            )
            metrics["CV Macro F1"] = float(search.best_score_)
            metrics["CV Std"] = float(search.cv_results_["std_test_score"][search.best_index_])
            metrics["Tuning Time (s)"] = float(tune_time)
            metrics["Fit Samples"] = int(n_fit)
            metrics["Best Params"] = clean_params
            self.metrics[name] = metrics
            print(
                f"         done: CV F1={search.best_score_:.4f} | Test Acc={metrics['Accuracy']:.4f} "
                f"MacroF1={metrics['Macro F1']:.4f} (tune={tune_time:.1f}s, fit={fit_time:.1f}s)",
                flush=True,
            )

        _ = rng  # reserved

    def compile_leaderboard(self) -> pd.DataFrame:
        """Create leaderboard DataFrame sorted primarily by Macro F1."""
        rows = []
        for name, m in self.metrics.items():
            rows.append({
                "Model Name": name,
                "Accuracy": m["Accuracy"],
                "Macro Precision": m.get("Macro Precision", m["Precision"]),
                "Macro Recall": m.get("Macro Recall", m["Recall"]),
                "Macro F1": m.get("Macro F1", m["F1-score"]),
                "Weighted F1": m.get("Weighted F1", m["F1-score"]),
                "ROC-AUC": m.get("ROC-AUC"),
                "F1-score": m.get("Macro F1", m["F1-score"]),
                "Precision": m.get("Macro Precision", m["Precision"]),
                "Recall": m.get("Macro Recall", m["Recall"]),
                "Training Time (s)": m.get("Training Time (s)"),
                "Inference Time (s)": m.get("Inference Time (s)"),
                "CV Macro F1": m.get("CV Macro F1"),
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.sort_values(by=["Macro F1", "Accuracy"], ascending=False).reset_index(drop=True)

    def get_interpretability_data(self) -> pd.DataFrame:
        interpretability_scores = {
            "Logistic Regression": 9.5,
            "Decision Tree": 9.0,
            "Naive Bayes": 8.0,
            "K-Nearest Neighbors": 7.0,
            "Random Forest": 5.0,
            "Gradient Boosting (XGBoost)": 4.0,
            "Support Vector Machine": 3.0,
            "Hybrid Neural Network (CNN-LSTM)": 1.0,
        }
        data = []
        for name, score in interpretability_scores.items():
            if name in self.metrics:
                data.append({
                    "Model": name,
                    "Interpretability Score (1-10)": score,
                    "Accuracy": self.metrics[name]["Accuracy"],
                    "F1-score": self.metrics[name].get("Macro F1", self.metrics[name]["F1-score"]),
                    "Type": "Machine Learning",
                })
        return pd.DataFrame(data)

    def save_pipeline(self, folder_path: str = "models/saved") -> None:
        os.makedirs(folder_path, exist_ok=True)
        with open(os.path.join(folder_path, "preprocessor.pkl"), "wb") as f:
            pickle.dump(self.preprocessor, f)
        with open(os.path.join(folder_path, "feature_names.pkl"), "wb") as f:
            pickle.dump(self.feature_names, f)
        for name, clf in self.models.items():
            fname = MODEL_FILENAMES.get(
                name, name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
            )
            with open(os.path.join(folder_path, fname), "wb") as f:
                pickle.dump(clf, f)

    def load_pipeline(self, folder_path: str = "models/saved") -> bool:
        prep_path = os.path.join(folder_path, "preprocessor.pkl")
        feat_path = os.path.join(folder_path, "feature_names.pkl")
        if not (os.path.isfile(prep_path) and os.path.isfile(feat_path)):
            return False

        with open(prep_path, "rb") as f:
            self.preprocessor = pickle.load(f)
        with open(feat_path, "rb") as f:
            self.feature_names = pickle.load(f)

        rev_map = {v: k for k, v in MODEL_FILENAMES.items()}
        for file in os.listdir(folder_path):
            if file.endswith(".pkl") and file not in ("preprocessor.pkl", "feature_names.pkl", "dl_preprocessor.pkl", "dl_seq_scaler.pkl"):
                name = rev_map.get(file)
                if name is None:
                    continue
                with open(os.path.join(folder_path, file), "rb") as f:
                    self.models[name] = pickle.load(f)
        return len(self.models) > 0
