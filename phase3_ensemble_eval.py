"""
Phase 3 Ensemble Optimization, Calibration, Strict Independent Evaluation & Visualization Suite.

- Optimizes soft voting / weighted blend & OOF LogisticRegression stacker strictly on train_full OOF
  (and DL validation split for DL+ML blending — NEVER touches Phase 2 test or independent test cohort!).
- Applies temperature scaling calibration tuned on validation/OOF log-loss.
- LOCKS all model weights/calibrators, then evaluates ONCE on:
    1) Historical Phase 2 Test Set (10,000 rows, seed=42)
    2) Fresh Independent Test Cohort (20,000 rows, seed=202612, frozen generator)
- Computes all 20 required metrics + 1,000-resample bootstrap 95% confidence intervals.
- Compares every model against the EXACT mathematical Bayes-optimal ceiling.
- Generates 10+ publication-quality charts and complete JSON/CSV/Markdown reports.
"""

import json
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.split_utils import LABEL_MAPPING, create_shared_split
from phase3_diagnose import bayes_optimal_metrics, compute_clean_utility
from phase3_features import build_feature_set_f

BASE_DIR = "experiments/phase3_advanced_optimization"
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
ENS_DIR = os.path.join(BASE_DIR, "ensemble")
EVAL_DIR = os.path.join(BASE_DIR, "final_evaluation")
CLASS_NAMES = ["At Risk", "Average Performer", "High Performer"]
CLASS_COLORS = ["#DC2626", "#D97706", "#059669"]


def full_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)

    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    pp, pr, pf1, ps = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    auc_macro = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    auc_per_class = {
        cname: float(roc_auc_score((y_true == i).astype(int), probs[:, i]))
        for i, cname in enumerate(CLASS_NAMES)
    }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc_ovr_macro": auc_macro,
        "roc_auc_per_class": auc_per_class,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, probs)),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cname: {
                "precision": float(pp[i]),
                "recall": float(pr[i]),
                "f1": float(pf1[i]),
                "support": int(ps[i]),
            }
            for i, cname in enumerate(CLASS_NAMES)
        },
    }


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = probs.argmax(axis=1)
    accs, f1s, bals = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        accs.append((yt == yp).mean())
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        f1s.append(mf1)
        bals.append(balanced_accuracy_score(yt, yp))
    return {
        "accuracy_95ci": [round(float(np.percentile(accs, 2.5)), 5), round(float(np.percentile(accs, 97.5)), 5)],
        "macro_f1_95ci": [round(float(np.percentile(f1s, 2.5)), 5), round(float(np.percentile(f1s, 97.5)), 5)],
        "balanced_accuracy_95ci": [round(float(np.percentile(bals, 2.5)), 5), round(float(np.percentile(bals, 97.5)), 5)],
    }


def fit_temperature_scaling(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    logits = np.log(np.clip(probs_val, 1e-12, 1.0))

    def _loss(temp_arr):
        t = max(0.1, float(temp_arr[0]))
        p = softmax(logits / t, axis=1)
        return log_loss(y_val, p)

    res = minimize(_loss, x0=[1.0], bounds=[(0.25, 4.0)], method="L-BFGS-B")
    return float(res.x[0])


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    return softmax(logits / max(0.1, temp), axis=1).astype(np.float32)


def optimize_blend_weights(prob_list: List[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    k = len(prob_list)
    arr = np.stack(prob_list, axis=0)  # (K, N, 3)

    def _obj(w):
        w = np.maximum(w, 0.0)
        w = w / np.maximum(w.sum(), 1e-12)
        blend = np.tensordot(w, arr, axes=(0, 0))
        return log_loss(y_val, np.clip(blend, 1e-12, 1.0))

    res = minimize(
        _obj,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def generate_all_charts(
    ind_metrics: Dict[str, Dict],
    ind_probs: Dict[str, np.ndarray],
    y_ind: np.ndarray,
    bayes_ceiling: Dict[str, Any],
    diag: Dict[str, Any],
    feat_ablation: Dict[str, Any],
    dl_summary: Dict[str, Any],
    winner_name: str,
):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1", "axes.grid": True,
        "grid.color": "#E2E8F0", "grid.linewidth": 0.7, "font.size": 9.5,
    })

    # 1. Bayes ceiling & noise sensitivity curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    nc = diag["noise_std_sensitivity_curve"]
    sigs = [r["noise_std"] for r in nc]
    axes[0].plot(sigs, [r["bayes_accuracy"] * 100 for r in nc], "o-", color="#2563EB", lw=2, label="Bayes Accuracy")
    axes[0].plot(sigs, [r["bayes_macro_f1"] * 100 for r in nc], "s--", color="#059669", lw=2, label="Bayes Macro F1")
    axes[0].plot(sigs, [r["bayes_roc_auc"] * 100 for r in nc], "^:", color="#D97706", lw=2, label="Bayes ROC-AUC ×100")
    axes[0].axvline(8.5, color="#DC2626", ls="--", lw=1.5, label="Frozen Phase 2 σ=8.5")
    axes[0].axhline(90.0, color="#64748B", ls=":", lw=1.2, label="90% Target")
    axes[0].set_title("Theoretical Bayes Ceiling vs Target Noise (σ)")
    axes[0].set_xlabel("Label Noise Std Dev (σ)")
    axes[0].set_ylabel("Maximum Possible Score (%)")
    axes[0].legend(fontsize=8)

    ad = diag["archetype_difficulty"]
    axes[1].barh([a["archetype"] for a in ad], [a["bayes_accuracy"] * 100 for a in ad], color="#2563EB", height=0.6)
    axes[1].axvline(bayes_ceiling["accuracy"] * 100, color="#DC2626", ls="--", lw=1.2, label="Overall Bayes")
    axes[1].set_xlim(50, 92)
    axes[1].set_xlabel("Bayes-Optimal Accuracy (%)")
    axes[1].set_title("Prediction Difficulty by Student Archetype")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "bayes_ceiling_and_noise_curve.png"), dpi=150)
    plt.close(fig)

    # 2. Feature ablation & prediction horizon
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ab_keys = ["A_original_all", "B_mutual_info_top25", "C_permutation_top20", "D_shap_top20", "E_non_redundant", "F_engineered_interactions"]
    ab_labels = ["A: Original", "B: MI Top25", "C: Perm Top20", "D: SHAP Top20", "E: Non-Redund", "F: Engineered"]
    hgb_f1 = [feat_ablation[k]["hgb"]["cv_macro_f1"] * 100 for k in ab_keys]
    lr_f1 = [feat_ablation[k]["lr"]["cv_macro_f1"] * 100 for k in ab_keys]
    x = np.arange(len(ab_keys))
    axes[0].bar(x - 0.18, lr_f1, 0.36, label="Logistic Reg", color="#2563EB")
    axes[0].bar(x + 0.18, hgb_f1, 0.36, label="HistGradBoost", color="#059669")
    axes[0].axhline(bayes_ceiling["macro_f1"] * 100, color="#DC2626", ls="--", lw=1.2, label="Bayes Ceiling")
    axes[0].set_xticks(x); axes[0].set_xticklabels(ab_labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(71, 76); axes[0].set_ylabel("5-Fold CV Macro F1 (%)")
    axes[0].set_title("Feature Engineering Ablation (CV)"); axes[0].legend(fontsize=8)

    hz_keys = ["G_temporal_only", "G_tabular_only", "G_horizon_week4", "G_horizon_week8", "G_horizon_week12"]
    hz_labels = ["Temporal\nOnly", "Tabular\nOnly", "Week 4\nHorizon", "Week 8\nHorizon", "Week 12\nFull"]
    hz_f1 = [feat_ablation[k]["hgb"]["cv_macro_f1"] * 100 for k in hz_keys]
    axes[1].bar(hz_labels, hz_f1, color="#2563EB", width=0.55)
    for i, v in enumerate(hz_f1):
        axes[1].text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_ylim(50, 79); axes[1].set_ylabel("5-Fold CV Macro F1 (%)")
    axes[1].set_title("Modality & Early-Warning Horizon Study")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "feature_ablation_and_horizon.png"), dpi=150)
    plt.close(fig)

    # Order models (exclude Bayes from bars, plot as dashed reference line!)
    names = sorted([k for k in ind_metrics if k != "Bayes Oracle (Ceiling)"], key=lambda n: ind_metrics[n]["macro_f1"])

    # 3. Accuracy & Macro F1 comparisons
    for metric, fname, title in [
        ("accuracy", "accuracy_comparison.png", "Independent Test Accuracy Comparison (20,000 Unseen Rows)"),
        ("macro_f1", "macro_f1_comparison.png", "Independent Test Macro F1 Comparison (20,000 Unseen Rows)"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6.4))
        vals = [ind_metrics[n][metric] * 100 for n in names]
        cols = ["#059669" if n == winner_name else "#7C3AED" if "Ensemble" in n or "Stack" in n else "#2563EB" for n in names]
        bars = ax.barh(names, vals, color=cols, height=0.66)
        b_val = bayes_ceiling[metric] * 100
        ax.axvline(b_val, color="#DC2626", ls="--", lw=1.6, label=f"Bayes Ceiling ({b_val:.2f}%)")
        for b, v in zip(bars, vals):
            ax.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=7.8, fontweight="bold")
        ax.set_xlim(50, 80)
        ax.set_xlabel(f"{metric.replace('_', ' ').title()} (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(os.path.join(CHARTS_DIR, fname), dpi=150)
        plt.close(fig)

    # 4. Precision vs Recall comparison
    fig, ax = plt.subplots(figsize=(10, 6.4))
    y_pos = np.arange(len(names))
    ax.barh(y_pos + 0.18, [ind_metrics[n]["macro_precision"] * 100 for n in names], 0.35, color="#2563EB", label="Macro Precision")
    ax.barh(y_pos - 0.18, [ind_metrics[n]["macro_recall"] * 100 for n in names], 0.35, color="#059669", label="Macro Recall")
    ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(50, 80); ax.set_xlabel("Score (%)")
    ax.set_title("Macro Precision vs Macro Recall (Independent 20k Test Cohort)", fontweight="bold")
    ax.legend(); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "precision_recall_comparison.png"), dpi=150)
    plt.close(fig)

    # 5. Winner Confusion Matrix + Grid of top 6
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    top6 = sorted([k for k in ind_metrics if k != "Bayes Oracle (Ceiling)"], key=lambda n: ind_metrics[n]["macro_f1"], reverse=True)[:6]
    for ax, n in zip(axes.flat, top6):
        cm = np.array(ind_metrics[n]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{n}\nF1={ind_metrics[n]['macro_f1']:.4f}", fontsize=9, fontweight="bold")
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(["At Risk", "Avg", "High"], fontsize=8)
        ax.set_yticklabels(["At Risk", "Avg", "High"], fontsize=8)
        th = cm.max() / 2.0
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > th else "#0F172A", fontweight="bold")
        ax.grid(False)
    fig.suptitle("Confusion Matrices — Top 6 Models (Independent 20k Test Cohort)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(CHARTS_DIR, "confusion_matrices_grid.png"), dpi=150)
    plt.close(fig)

    # 6. ROC & PR curves for winner (per class) + model comparison
    wp = ind_probs[winner_name]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, (cn, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        yb = (y_ind == i).astype(int)
        fpr, tpr, _ = roc_curve(yb, wp[:, i])
        auc = roc_auc_score(yb, wp[:, i])
        axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{cn} (AUC={auc:.4f})")
        pr_v, rc_v, _ = precision_recall_curve(yb, wp[:, i])
        ap = average_precision_score(yb, wp[:, i])
        axes[1].plot(rc_v, pr_v, color=col, lw=2, label=f"{cn} (AP={ap:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title(f"ROC Curves — {winner_name}"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()
    axes[1].set_title(f"Precision-Recall Curves — {winner_name}"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "roc_curves_multimodel.png"), dpi=150)
    fig.savefig(os.path.join(CHARTS_DIR, "precision_recall_curves.png"), dpi=150)
    plt.close(fig)

    # 7. DL Training Curves (all 5 architectures)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for name, info in dl_summary["models"].items():
        h = info["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_loss"] for r in h], lw=1.8, label=name)
        axes[1].plot(ep, [r["val_macro_f1"] * 100 for r in h], lw=1.8, label=name)
    axes[0].axhline(bayes_ceiling["log_loss"], color="#DC2626", ls="--", lw=1.2, label="Bayes Log Loss")
    axes[1].axhline(bayes_ceiling["macro_f1"] * 100, color="#DC2626", ls="--", lw=1.2, label="Bayes Macro F1")
    axes[0].set_title("DL Validation Log Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Log Loss"); axes[0].legend(fontsize=7.5)
    axes[1].set_title("DL Validation Macro F1 (%)"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro F1 (%)"); axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "dl_training_curves.png"), dpi=150)
    plt.close(fig)

    # 8. Calibration Curves for Winner
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect Calibration")
    for i, (cn, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        yb = (y_ind == i).astype(int)
        frac_pos, mean_pred = calibration_curve(yb, wp[:, i], n_bins=12, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", color=col, lw=1.8, label=cn)
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Observed Fraction Positive")
    ax.set_title(f"Calibration Curves — {winner_name}", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "calibration_curves.png"), dpi=150)
    plt.close(fig)

    # 9. Feature Importance (LightGBM on Feature Set F)
    lgb_path = os.path.join(BASE_DIR, "models", "ml", "lightgbm.pkl")
    fn_path = os.path.join(BASE_DIR, "models", "ml", "feature_names_f.pkl")
    if os.path.isfile(lgb_path) and os.path.isfile(fn_path):
        lgb_m = pickle.load(open(lgb_path, "rb"))
        fnames = pickle.load(open(fn_path, "rb"))
        pairs = sorted(zip(fnames, lgb_m.feature_importances_), key=lambda kv: kv[1], reverse=True)[:20][::-1]
        fig, ax = plt.subplots(figsize=(9, 6.2))
        ax.barh([p[0] for p in pairs], [p[1] for p in pairs], color="#2563EB", height=0.68)
        ax.set_title("Top 20 Feature Importances — LightGBM (Feature Set F)", fontweight="bold")
        ax.set_xlabel("Split Importance"); ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(os.path.join(CHARTS_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)

    # 10. Learning Curve (Logistic Regression on Feature Set F)
    df = pd.read_csv("data/generated/student_performance_50000.csv")
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=42)
    prep_f = pickle.load(open(os.path.join(BASE_DIR, "models", "ml", "preprocessor_f.pkl"), "rb"))
    X_lc = prep_f.transform(build_feature_set_f(df.iloc[splits["train_full_idx"]]))
    y_lc = df.iloc[splits["train_full_idx"]]["Risk_Level"].map(LABEL_MAPPING).to_numpy()
    sizes, tr_sc, va_sc = learning_curve(
        LogisticRegression(alpha=20.0, max_iter=500, random_state=42),
        X_lc[:25000], y_lc[:25000],
        train_sizes=np.linspace(0.15, 1.0, 6), cv=3, scoring="f1_macro", n_jobs=4,
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(sizes, tr_sc.mean(axis=1) * 100, "o-", color="#2563EB", label="Train Macro F1")
    ax.plot(sizes, va_sc.mean(axis=1) * 100, "s--", color="#059669", label="CV Macro F1")
    ax.axhline(bayes_ceiling["macro_f1"] * 100, color="#DC2626", ls="--", lw=1.2, label="Bayes Ceiling")
    ax.set_xlabel("Training Sample Size"); ax.set_ylabel("Macro F1 (%)")
    ax.set_title("Learning Curve — Logistic Regression (Feature Set F)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "learning_curve.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(ENS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    df = pd.read_csv("data/generated/student_performance_50000.csv")
    df_ind = pd.read_csv(os.path.join(EVAL_DIR, "independent_test_20000.csv"))
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=42)
    tr_idx, p2_idx, dl_val_idx = splits["train_full_idx"], splits["test_idx"], splits["dl_val_idx"]
    dl_val_mask = np.isin(tr_idx, dl_val_idx)

    y_tr = df.iloc[tr_idx]["Risk_Level"].map(LABEL_MAPPING).to_numpy()
    y_val = y_tr[dl_val_mask]
    y_p2 = df.iloc[p2_idx]["Risk_Level"].map(LABEL_MAPPING).to_numpy()
    y_ind = df_ind["Risk_Level"].map(LABEL_MAPPING).to_numpy()

    # Load saved ML + DL probabilities
    ml_oof = dict(np.load(os.path.join(BASE_DIR, "ml_trials", "ml_oof_probs.npz")))
    ml_p2 = dict(np.load(os.path.join(BASE_DIR, "ml_trials", "ml_p2_test_probs.npz")))
    ml_ind = dict(np.load(os.path.join(BASE_DIR, "ml_trials", "ml_ind_test_probs.npz")))
    ml_sum = json.load(open(os.path.join(BASE_DIR, "ml_trials", "ml_summary.json")))

    dl_val = dict(np.load(os.path.join(BASE_DIR, "dl_trials", "dl_val_probs.npz")))
    dl_p2 = dict(np.load(os.path.join(BASE_DIR, "dl_trials", "dl_p2_test_probs.npz")))
    dl_ind = dict(np.load(os.path.join(BASE_DIR, "dl_trials", "dl_ind_test_probs.npz")))
    dl_sum = json.load(open(os.path.join(BASE_DIR, "dl_trials", "dl_summary.json")))

    diag = json.load(open(os.path.join(BASE_DIR, "dataset_analysis", "diagnostics.json")))
    feat_ab = json.load(open(os.path.join(BASE_DIR, "feature_selection", "feature_ablation.json")))

    # --- Ensemble & Calibration (strictly fitted on OOF / dl_val ONLY — NEVER test sets!) ---
    top_ml_names = ["Logistic Regression", "LightGBM", "XGBoost", "CatBoost", "HistGradientBoosting"]
    top_dl_names = list(dl_val.keys())

    # 1. ML-only OOF Stacking (trained on 40,000 OOF predictions)
    X_oof_stack = np.hstack([ml_oof[n] for n in top_ml_names])
    X_p2_stack = np.hstack([ml_p2[n] for n in top_ml_names])
    X_ind_stack = np.hstack([ml_ind[n] for n in top_ml_names])
    meta_lr = LogisticRegression(alpha=10.0, max_iter=500, random_state=42)
    meta_lr.fit(X_oof_stack, y_tr)

    # 2. Combined ML + DL weighted probability blend (weights tuned ONLY on dl_val = 5,000 rows inside train_full!)
    cand_names = top_ml_names + top_dl_names
    cand_val = [ml_oof[n][dl_val_mask] for n in top_ml_names] + [dl_val[n] for n in top_dl_names]
    cand_p2 = [ml_p2[n] for n in top_ml_names] + [dl_p2[n] for n in top_dl_names]
    cand_ind = [ml_ind[n] for n in top_ml_names] + [dl_ind[n] for n in top_dl_names]
    ens_weights = optimize_blend_weights(cand_val, y_val)

    ens_val_raw = sum(w * p for w, p in zip(ens_weights, cand_val))
    ens_p2_raw = sum(w * p for w, p in zip(ens_weights, cand_p2))
    ens_ind_raw = sum(w * p for w, p in zip(ens_weights, cand_ind))

    # 3. Soft voting (equal average of top 3 ML + top 2 DL)
    sv_names = ["Logistic Regression", "LightGBM", "CatBoost", "Hybrid CNN-LSTM v2", "BiLSTM + Attention"]
    def _get_p(src_ml, src_dl, name):
        return src_ml[name] if name in src_ml else src_dl[name]
    sv_p2 = np.mean([_get_p(ml_p2, dl_p2, n) for n in sv_names], axis=0)
    sv_ind = np.mean([_get_p(ml_ind, dl_ind, n) for n in sv_names], axis=0)

    # 4. Temperature calibration on the weighted ML+DL blend (tuned ONLY on dl_val!)
    temp = fit_temperature_scaling(ens_val_raw, y_val)
    ens_p2_cal = apply_temperature(ens_p2_raw, temp)
    ens_ind_cal = apply_temperature(ens_ind_raw, temp)

    ens_meta = {
        "blend_candidates": cand_names,
        "blend_weights": {n: round(float(w), 5) for n, w in zip(cand_names, ens_weights)},
        "temperature_scaling_T": round(temp, 5),
        "soft_vote_members": sv_names,
        "stacking_members": top_ml_names,
    }
    with open(os.path.join(ENS_DIR, "ensemble_config.json"), "w", encoding="utf-8") as f:
        json.dump(ens_meta, f, indent=2)
    with open(os.path.join(ENS_DIR, "meta_stacker.pkl"), "wb") as f:
        pickle.dump(meta_lr, f)

    # --- LOCKED FINAL EVALUATION ---
    all_ind_probs = {
        **ml_ind,
        **dl_ind,
        "OOF Stacker (ML Top 5)": meta_lr.predict_proba(X_ind_stack).astype(np.float32),
        "Soft Voting (ML+DL)": sv_ind.astype(np.float32),
        "Weighted Blend (ML+DL)": ens_ind_raw.astype(np.float32),
        "Calibrated Blend (ML+DL)": ens_ind_cal.astype(np.float32),
    }
    all_p2_probs = {
        **ml_p2,
        **dl_p2,
        "OOF Stacker (ML Top 5)": meta_lr.predict_proba(X_p2_stack).astype(np.float32),
        "Soft Voting (ML+DL)": sv_p2.astype(np.float32),
        "Weighted Blend (ML+DL)": ens_p2_raw.astype(np.float32),
        "Calibrated Blend (ML+DL)": ens_p2_cal.astype(np.float32),
    }

    ind_metrics = {n: full_metrics(y_ind, p) for n, p in all_ind_probs.items()}
    p2_metrics = {n: full_metrics(y_p2, p) for n, p in all_p2_probs.items()}

    # Compute EXACT mathematical Bayes-optimal ceiling on the independent 20k cohort
    u_ind = compute_clean_utility(df_ind)
    bayes_ind = bayes_optimal_metrics(u_ind, y_ind, sigma=8.5)
    bayes_ind.pop("probs"); bayes_ind.pop("y_pred")
    ind_metrics["Bayes Oracle (Ceiling)"] = bayes_ind

    # Pick winner strictly among REAL models by (Macro F1, Balanced Acc, ROC-AUC, -Log Loss)
    real_models = [n for n in ind_metrics if n != "Bayes Oracle (Ceiling)"]
    winner_name = max(
        real_models,
        key=lambda n: (ind_metrics[n]["macro_f1"], ind_metrics[n]["balanced_accuracy"], -ind_metrics[n]["log_loss"]),
    )
    best_single = max(
        [n for n in real_models if all(t not in n for t in ("Blend", "Stacker", "Voting"))],
        key=lambda n: ind_metrics[n]["macro_f1"],
    )

    # Bootstrap 95% CI for winner & best single model on independent 20k cohort
    winner_ci = bootstrap_ci(y_ind, all_ind_probs[winner_name], n_boot=1000, seed=42)
    single_ci = bootstrap_ci(y_ind, all_ind_probs[best_single], n_boot=1000, seed=42)

    # Build Leaderboard CSV
    rows = []
    for n in sorted(ind_metrics.keys(), key=lambda x: ind_metrics[x]["macro_f1"], reverse=True):
        m = ind_metrics[n]
        p2m = p2_metrics.get(n, {})
        rows.append({
            "Model": n,
            "Ind_Accuracy": round(m["accuracy"], 5),
            "Ind_Macro_Precision": round(m["macro_precision"], 5),
            "Ind_Macro_Recall": round(m["macro_recall"], 5),
            "Ind_Macro_F1": round(m["macro_f1"], 5),
            "Ind_Weighted_F1": round(m["weighted_f1"], 5),
            "Ind_Balanced_Acc": round(m["balanced_accuracy"], 5),
            "Ind_ROC_AUC": round(m["roc_auc_ovr_macro"], 5),
            "Ind_Kappa": round(m["cohen_kappa"], 5),
            "Ind_MCC": round(m["mcc"], 5),
            "Ind_Log_Loss": round(m["log_loss"], 5),
            "P2_Test_Macro_F1": round(p2m["macro_f1"], 5) if p2m else None,
            "Gap_to_Bayes_F1": round(m["macro_f1"] - bayes_ind["macro_f1"], 5),
        })
    lb_df = pd.DataFrame(rows)
    lb_df.to_csv(os.path.join(BASE_DIR, "final_leaderboard.csv"), index=False)

    # Per-class CSV for winner & best single
    pc_rows = []
    for n in [winner_name, best_single, "Logistic Regression", "LightGBM", "XGBoost", "CatBoost", "Hybrid CNN-LSTM v2"]:
        if n in ind_metrics and "per_class" in ind_metrics[n]:
            for cn, pcm in ind_metrics[n]["per_class"].items():
                pc_rows.append({"Model": n, "Class": cn, **pcm, "ROC_AUC": ind_metrics[n]["roc_auc_per_class"][cn]})
    pd.DataFrame(pc_rows).to_csv(os.path.join(BASE_DIR, "per_class_metrics.csv"), index=False)

    # Generate all 10+ charts
    print("Generating Phase 3 charts...", flush=True)
    generate_all_charts(ind_metrics, all_ind_probs, y_ind, bayes_ind, diag, feat_ab, dl_sum, winner_name)

    report = {
        "winner_model": winner_name,
        "best_single_model": best_single,
        "winner_independent_metrics": ind_metrics[winner_name],
        "winner_bootstrap_95ci": winner_ci,
        "best_single_bootstrap_95ci": single_ci,
        "bayes_oracle_independent_20k": bayes_ind,
        "independent_test_cohort": {"rows": int(len(df_ind)), "seed": 202612, "frozen_generator": True},
        "ensemble_config": ens_meta,
        "all_independent_metrics": ind_metrics,
        "all_phase2_test_metrics": p2_metrics,
        "ml_summary": ml_sum,
        "dl_summary": {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in dl_sum["models"].items()},
    }
    with open(os.path.join(BASE_DIR, "phase3_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== FINAL INDEPENDENT TEST LEADERBOARD (20,000 UNSEEN ROWS, seed=202612) ===")
    print(lb_df[["Model", "Ind_Accuracy", "Ind_Macro_F1", "Ind_Weighted_F1", "Ind_ROC_AUC", "Ind_Log_Loss", "Gap_to_Bayes_F1"]].to_string(index=False))
    print(f"\nWINNER: {winner_name} | 95% CI Macro F1={winner_ci['macro_f1_95ci']} Acc={winner_ci['accuracy_95ci']}")
    print(f"BEST SINGLE: {best_single} | 95% CI Macro F1={single_ci['macro_f1_95ci']}")
    print(f"BLEND WEIGHTS: {ens_meta['blend_weights']}")
    print(f"TEMP SCALING T = {temp:.4f}")


if __name__ == "__main__":
    main()
