"""Phase 3 Step 1: Mathematical diagnosis of why Phase 2 models plateau near ~73.8% Macro F1."""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.split_utils import LABEL_MAPPING, create_shared_split
from data.student_data_generator import (
    ARCHETYPE_NAMES,
    POST_HOC_FEATURES,
    WEEKLY_HOURS_COLS,
    WEEKLY_LOGINS_COLS,
    StudentDataGenerator,
)

OUT_DIR = "experiments/phase3_advanced_optimization/dataset_analysis"
CLASS_NAMES = ["At Risk", "Average Performer", "High Performer"]


def compute_clean_utility(df: pd.DataFrame) -> np.ndarray:
    """Recompute the EXACT noise-free latent utility defined in StudentDataGenerator.assign_labels."""
    att = df["Attendance_Rate"].to_numpy(dtype=float)
    mid = df["Past_Midterm_Score"].to_numpy(dtype=float)
    quiz = df["Quiz_Average"].to_numpy(dtype=float)
    hours = df["Study_Hours_Per_Week"].to_numpy(dtype=float)
    logins = df["LMS_Logins"].to_numpy(dtype=float)
    forum = df["Forum_Posts"].to_numpy(dtype=float)
    delay = df["Assignment_Submission_Delay"].to_numpy(dtype=float)

    w_h = df[WEEKLY_HOURS_COLS].to_numpy(dtype=float)
    w_l = df[WEEKLY_LOGINS_COLS].to_numpy(dtype=float)
    early_h, late_h = w_h[:, :4].mean(axis=1), w_h[:, 8:].mean(axis=1)
    early_l, late_l = w_l[:, :4].mean(axis=1), w_l[:, 8:].mean(axis=1)

    hours_momentum = (late_h - early_h) / (early_h + late_h + 2.0)
    login_momentum = (late_l - early_l) / (early_l + late_l + 1.5)
    temporal_volatility = w_h.std(axis=1) / (w_h.mean(axis=1) + 1.0)

    academic_core = 0.32 * quiz + 0.28 * mid
    attendance_term = 22.0 * (att / 100.0) ** 1.35
    study_term = 8.5 * np.log1p(np.maximum(0.0, hours))
    lms_diminishing = 4.2 * np.log1p(np.maximum(0.0, logins) / 10.0) + 1.6 * np.log1p(np.maximum(0.0, forum))
    synergy_term = 4.5 * ((att / 100.0) * (quiz / 100.0))
    temporal_term = 14.0 * hours_momentum + 8.5 * login_momentum - 5.5 * np.clip(temporal_volatility, 0.0, 1.2)
    delay_penalty = 2.1 * np.maximum(0.0, delay) + 0.14 * np.maximum(0.0, delay) ** 2 - 0.35 * np.minimum(0.0, delay)

    return (
        academic_core + attendance_term + study_term + lms_diminishing
        + synergy_term + temporal_term - delay_penalty
    )


def bayes_optimal_metrics(u_clean: np.ndarray, y_true: np.ndarray, sigma: float = 8.5):
    """Exact Bayes-optimal posterior probabilities P(Y=c | X) for Y = bins(u_clean + N(0, sigma^2))."""
    if sigma <= 1e-9:
        probs = np.zeros((len(u_clean), 3))
        probs[u_clean < 72.0, 0] = 1.0
        probs[(u_clean >= 72.0) & (u_clean < 91.0), 1] = 1.0
        probs[u_clean >= 91.0, 2] = 1.0
    else:
        p0 = norm.cdf((72.0 - u_clean) / sigma)
        p2 = 1.0 - norm.cdf((91.0 - u_clean) / sigma)
        p1 = np.clip(1.0 - p0 - p2, 0.0, 1.0)
        probs = np.stack([p0, p1, p2], axis=1)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_f1": float(wf1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, probs)),
        "probs": probs,
        "y_pred": y_pred,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gen = StudentDataGenerator(seed=42)
    raw_arch = gen.generate_raw_data(50000, include_archetype=True)
    archetypes = raw_arch["_Archetype"].to_numpy()
    df = pd.read_csv("data/generated/student_performance_50000.csv")
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=42)
    test_idx = splits["test_idx"]

    u_clean = compute_clean_utility(df)
    y_all = df["Risk_Level"].map(LABEL_MAPPING).to_numpy()

    # Exact Bayes ceiling on the untouched Phase 2 test set
    bayes_test = bayes_optimal_metrics(u_clean[test_idx], y_all[test_idx], sigma=8.5)
    bayes_probs_test = bayes_test.pop("probs")
    bayes_pred_test = bayes_test.pop("y_pred")

    # Analytical SNR and class overlap
    u_std = float(np.std(u_clean))
    noise_std = 8.5
    snr_variance_explained = float((u_std ** 2) / (u_std ** 2 + noise_std ** 2))
    boundary_band_5 = float((((np.abs(u_clean - 72.0) < 5.0) | (np.abs(u_clean - 91.0) < 5.0))).mean() * 100)
    boundary_band_85 = float((((np.abs(u_clean - 72.0) < 8.5) | (np.abs(u_clean - 91.0) < 8.5))).mean() * 100)

    # Analytical noise-std curve (what Bayes ceiling WOULD be under different noise levels — theoretical only!)
    rng = np.random.default_rng(1234)
    z = rng.normal(0.0, 1.0, size=len(test_idx))
    noise_curve = []
    for sig in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5, 10.0]:
        u_sim = u_clean[test_idx] + sig * z
        y_sim = np.where(u_sim >= 91.0, 2, np.where(u_sim >= 72.0, 1, 0))
        bm = bayes_optimal_metrics(u_clean[test_idx], y_sim, sigma=sig)
        noise_curve.append({
            "noise_std": sig,
            "bayes_accuracy": round(bm["accuracy"], 4),
            "bayes_macro_f1": round(bm["macro_f1"], 4),
            "bayes_roc_auc": round(bm["roc_auc_ovr_macro"], 4),
            "bayes_log_loss": round(bm["log_loss"], 4),
            "r2_signal_share": round((u_std ** 2) / (u_std ** 2 + sig ** 2), 4),
        })

    # Per-archetype Bayes accuracy (prediction difficulty by archetype)
    arch_diff = []
    for arch in ARCHETYPE_NAMES:
        m = archetypes[test_idx] == arch
        if m.sum() == 0:
            continue
        arch_diff.append({
            "archetype": arch,
            "test_count": int(m.sum()),
            "bayes_accuracy": round(float(accuracy_score(y_all[test_idx][m], bayes_pred_test[m])), 4),
            "mean_utility": round(float(u_clean[test_idx][m].mean()), 2),
            "at_risk_rate": round(float((y_all[test_idx][m] == 0).mean()), 4),
            "high_perf_rate": round(float((y_all[test_idx][m] == 2).mean()), 4),
            "avg_max_bayes_prob": round(float(bayes_probs_test[m].max(axis=1).mean()), 4),
        })
    arch_diff.sort(key=lambda x: x["bayes_accuracy"])

    # Mutual Information (using train split only, stratified 15k sample for speed)
    tr_idx = splits["train_full_idx"][:15000]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in POST_HOC_FEATURES]
    mi = mutual_info_classif(df.iloc[tr_idx][num_cols], y_all[tr_idx], random_state=42)
    mi_ranked = sorted(
        [{"feature": c, "mutual_info": round(float(v), 5)} for c, v in zip(num_cols, mi)],
        key=lambda x: x["mutual_info"],
        reverse=True,
    )

    # Redundant feature pairs (|r| > 0.80)
    corr_mat = df.iloc[tr_idx][num_cols].corr()
    redundant = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            r = float(corr_mat.iloc[i, j])
            if abs(r) >= 0.80:
                redundant.append({"f1": num_cols[i], "f2": num_cols[j], "r": round(r, 4)})
    redundant.sort(key=lambda x: abs(x["r"]), reverse=True)

    # Class-wise utility overlap stats
    class_util_stats = {}
    for cid, cname in enumerate(CLASS_NAMES):
        vals = u_clean[y_all == cid]
        class_util_stats[cname] = {
            "count": int(len(vals)),
            "clean_utility_mean": round(float(vals.mean()), 2),
            "clean_utility_std": round(float(vals.std()), 2),
            "clean_utility_p10": round(float(np.percentile(vals, 10)), 2),
            "clean_utility_p90": round(float(np.percentile(vals, 90)), 2),
        }

    # Exact Bayes accuracy comparison vs Phase 2 best model (0.7377 / 0.7383)
    gap_acc = bayes_test["accuracy"] - 0.7377
    gap_f1 = bayes_test["macro_f1"] - 0.7383

    report = {
        "signal_std": round(u_std, 4),
        "noise_std": noise_std,
        "signal_variance_share_r2": round(snr_variance_explained, 4),
        "pct_within_5pts_of_threshold": round(boundary_band_5, 2),
        "pct_within_1sigma_of_threshold": round(boundary_band_85, 2),
        "bayes_optimal_test_ceiling": {k: round(v, 5) for k, v in bayes_test.items()},
        "phase2_best_hybrid_cnn_lstm": {
            "accuracy": 0.7377,
            "macro_f1": 0.7383,
            "roc_auc_ovr_macro": 0.8913,
        },
        "gap_to_bayes_ceiling": {
            "accuracy_gap": round(gap_acc, 5),
            "macro_f1_gap": round(gap_f1, 5),
            "roc_auc_gap": round(bayes_test["roc_auc_ovr_macro"] - 0.8913, 5),
        },
        "noise_std_sensitivity_curve": noise_curve,
        "archetype_difficulty": arch_diff,
        "class_utility_overlap": class_util_stats,
        "top_mutual_information": mi_ranked,
        "redundant_pairs_abs_r_ge_0_80": redundant[:25],
    }

    with open(os.path.join(OUT_DIR, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== EXACT BAYES-OPTIMAL CEILING (Phase 2 Dataset, sigma=8.5) ===")
    print(f"Signal std(u_clean): {u_std:.2f} | Noise std: {noise_std:.2f} | Signal R^2 share: {snr_variance_explained*100:.1f}%")
    print(f"Students within 1 sigma (8.5 pts) of class threshold: {boundary_band_85:.1f}%")
    for k, v in bayes_test.items():
        print(f"  Bayes {k:20s}: {v:.4f}")
    print(f"\nPhase 2 Best Hybrid CNN-LSTM vs Bayes Optimal Ceiling:")
    print(f"  Accuracy : 0.7377 vs {bayes_test['accuracy']:.4f}  (GAP = {gap_acc*100:+.2f}%)")
    print(f"  Macro F1 : 0.7383 vs {bayes_test['macro_f1']:.4f}  (GAP = {gap_f1*100:+.2f}%)")
    print(f"  ROC-AUC  : 0.8913 vs {bayes_test['roc_auc_ovr_macro']:.4f}  (GAP = {(bayes_test['roc_auc_ovr_macro']-0.8913):+.4f})")
    print("\n=== NOISE STD SENSITIVITY (Analytical Bayes Ceiling) ===")
    for row in noise_curve:
        print(f"  sigma={row['noise_std']:4.1f} -> Acc={row['bayes_accuracy']:.4f} | MacroF1={row['bayes_macro_f1']:.4f} | AUC={row['bayes_roc_auc']:.4f} | R^2={row['r2_signal_share']:.3f}")
    print("\n=== ARCHETYPE PREDICTION DIFFICULTY ===")
    for a in arch_diff:
        print(f"  {a['archetype']:30s} n={a['test_count']:4d} | BayesAcc={a['bayes_accuracy']:.4f} | meanU={a['mean_utility']:5.1f} | AtRisk={a['at_risk_rate']:.2f} High={a['high_perf_rate']:.2f}")
    print("\n=== TOP 12 MUTUAL INFORMATION ===")
    for m in mi_ranked[:12]:
        print(f"  {m['feature']:30s}: {m['mutual_info']:.5f}")
    print(f"\nRedundant feature pairs (|r| >= 0.80): {len(redundant)}")


if __name__ == "__main__":
    main()
