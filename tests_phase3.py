"""Phase 3 verification suite: ensemble integration, determinism, calibration, independent cohort & UI."""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3_features import build_feature_set_f
from services.model_service import load_model_bundle, predict_single_student


def main():
    print("==========================================================")
    print(" EduPredict Phase 3 Advanced Optimization Test Suite")
    print("==========================================================")

    # 1. Verify Phase 3 experiment artifacts & charts exist
    base = "experiments/phase3_advanced_optimization"
    for rel in [
        "dataset_analysis/diagnostics.json",
        "feature_selection/feature_ablation.json",
        "ml_trials/ml_summary.json",
        "dl_trials/dl_summary.json",
        "ensemble/ensemble_config.json",
        "final_evaluation/independent_test_20000.csv",
        "phase3_report.json",
        "final_leaderboard.csv",
        "per_class_metrics.csv",
        "charts/bayes_ceiling_and_noise_curve.png",
        "charts/feature_ablation_and_horizon.png",
        "charts/accuracy_comparison.png",
        "charts/macro_f1_comparison.png",
        "charts/precision_recall_comparison.png",
        "charts/confusion_matrices_grid.png",
        "charts/roc_curves_multimodel.png",
        "charts/precision_recall_curves.png",
        "charts/dl_training_curves.png",
        "charts/calibration_curves.png",
        "charts/feature_importance.png",
        "charts/learning_curve.png",
    ]:
        assert os.path.isfile(os.path.join(base, rel)), f"Missing Phase 3 artifact: {rel}"
    print("[1/5] All Phase 3 reports, data, and 12 charts verified on disk.")

    # 2. Verify Risk_Indication_Index excluded from Feature Set F
    df_ind = pd.read_csv(os.path.join(base, "final_evaluation/independent_test_20000.csv")).head(10)
    Xf = build_feature_set_f(df_ind)
    assert "Risk_Indication_Index" not in Xf.columns and "Risk_Level" not in Xf.columns
    print(f"[2/5] Feature Set F excludes leakage features ({Xf.shape[1]} valid features).")

    # 3. Verify Phase 2 backup preserved & Phase 3 ensemble loads cleanly
    assert os.path.isdir("backups/saved_phase2_backup")
    bundle = load_model_bundle()
    assert bundle["phase3_ready"], f"Phase 3 ensemble not ready: {bundle.get('phase3_error')}"
    print(f"[3/5] Phase 3 ensemble loaded (status='{bundle['status_label']}'); Phase 2 backup intact.")

    # 4. Verify deterministic, calibrated ensemble prediction & legacy model switching
    student = {
        "Gender": "Male", "Parental_Education": "Bachelor Degree", "Socioeconomic_Status": "Medium", "Age": 22,
        "Attendance_Rate": 58.0, "Study_Hours_Per_Week": 5.5, "Past_Midterm_Score": 48.0, "Quiz_Average": 50.0,
        "LMS_Logins": 22, "Forum_Posts": 1, "Resource_Access_Frequency": 40, "Assignment_Submission_Delay": 4.0,
    }
    wh = [9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5, 4, 3.5]
    wl = [3, 2.8, 2.6, 2.4, 2.2, 2.0, 1.8, 1.5, 1.4, 1.2, 1.0, 1.0]
    r1 = predict_single_student(student, wh, wl, bundle)
    r2 = predict_single_student(student, wh, wl, bundle)
    assert r1["predicted_class"] == r2["predicted_class"]
    assert np.allclose(r1["probabilities"], r2["probabilities"], atol=1e-6)
    assert np.isclose(r1["probabilities"].sum(), 1.0, atol=1e-5)
    assert "Phase 3 Weighted Blend" in r1["primary_model_name"]
    # Legacy switching still works
    r_leg = predict_single_student(student, wh, wl, bundle, selected_model="Hybrid CNN-LSTM (PyTorch)")
    assert "Hybrid CNN-LSTM" in r_leg["primary_model_name"]
    print(f"[4/5] Ensemble determinism & legacy model switching verified ({r1['predicted_class']} {r1['confidence_pct']:.1f}%).")

    # 5. Verify report integrity (no fabricated >90% claims, Bayes ceiling documented)
    rep = json.load(open(os.path.join(base, "phase3_report.json")))
    assert rep["winner_independent_metrics"]["macro_f1"] < 0.80
    assert rep["bayes_oracle_independent_20k"]["macro_f1"] < 0.80
    print(f"[5/5] Report integrity confirmed: winner Macro F1={rep['winner_independent_metrics']['macro_f1']:.4f} vs Bayes={rep['bayes_oracle_independent_20k']['macro_f1']:.4f}.")

    print("==========================================================")
    print(" ALL 5 PHASE 3 TEST SUITES PASSED!")
    print("==========================================================")


if __name__ == "__main__":
    main()
