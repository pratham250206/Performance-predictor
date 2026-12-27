"""Final production release QA suite for EduPredict."""

import io
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.feature_engineering import build_feature_set_f
from services.model_service import (
    get_cached_xai_explainer,
    get_phase3_production_metrics,
    get_saved_artifacts_status,
    load_model_bundle,
    predict_batch_phase3,
    predict_single_student,
)
from utils.batch_predictor import CATEGORIES, OPTIONAL, REQUIRED, WEEKS, validate as batch_validate


def main():
    print("==========================================================")
    print(" EduPredict Final Production QA Suite")
    print("==========================================================")

    # 1. Production artifacts & lightweight loading (no legacy 302MB RF!)
    status = get_saved_artifacts_status()
    assert status["phase3_ready"], "Phase 3 ensemble must be ready!"
    assert status["status_label"] == "Phase 3 Ensemble Ready"
    load_model_bundle.clear()
    bundle = load_model_bundle(include_legacy=False)
    assert bundle["phase3_ready"] and not bundle["legacy_loaded"], "Default path must NOT load legacy 302MB models!"
    p3 = bundle["phase3_ensemble"]
    assert p3["xai_background"] is not None and p3["xai_test_sample"] is not None
    assert "Risk_Indication_Index" not in p3["feature_names"]
    print("[1/9] Lightweight Phase 3-only loading verified (legacy_loaded=False).")

    # 2. Demo CSV validation & real inference check
    demo_csv = pd.read_csv("data/demo/edupredict_demo_students.csv")
    assert len(demo_csv) == 36
    assert demo_csv.isna().sum().sum() == 0
    assert demo_csv["Student_Name"].nunique() == 36
    edu_levels = sorted(demo_csv["Parental_Education"].unique().tolist())
    clean, errs = batch_validate(demo_csv, edu_levels)
    assert not errs, f"Demo CSV validation errors: {errs}"
    batch_probs = predict_batch_phase3(clean[["Student_Name", *CATEGORIES, *REQUIRED, *OPTIONAL, *WEEKS]], bundle)
    preds = batch_probs.argmax(axis=1)
    assert set(preds.tolist()) == {0, 1, 2}, f"Demo CSV must cover all 3 classes, got {set(preds.tolist())}"
    print("[2/9] Demo CSV valid, zero duplicates, all 3 classes produced by real inference.")

    # 3. Single-student vs Batch consistency (identical probabilities!)
    first = clean.iloc[0]
    row_dict = {
        k: first[k] for k in ["Gender", "Parental_Education", "Socioeconomic_Status", "Age",
                              "Attendance_Rate", "Study_Hours_Per_Week", "Past_Midterm_Score",
                              "Quiz_Average", "LMS_Logins", "Forum_Posts",
                              "Resource_Access_Frequency", "Assignment_Submission_Delay"]
    }
    wh = [float(first[f"W{i}_Study_Hours"]) for i in range(1, 13)]
    total_h = sum(wh)
    wl = [(h / total_h) * float(first["LMS_Logins"]) if total_h > 0 else float(first["LMS_Logins"]) / 12.0 for h in wh]
    single = predict_single_student(row_dict, wh, wl, bundle)
    assert np.allclose(single["probabilities"], batch_probs[0], atol=1e-5), "Single vs Batch mismatch!"
    print("[3/9] Single-student and batch inference match exactly (atol=1e-5).")

    # 4. Determinism check
    single2 = predict_single_student(row_dict, wh, wl, bundle)
    assert np.allclose(single["probabilities"], single2["probabilities"], atol=1e-6)
    print("[4/9] Prediction determinism verified.")

    # 5. SHAP/LIME correspond to actual Phase 3 XGBoost member (Feature Set F)
    explainer = get_cached_xai_explainer("phase3_xgb")
    assert explainer is not None
    assert len(explainer.feature_names) == p3["xai_background"].shape[1]
    shap_fig, _ = explainer.get_shap_global_plot(p3["xai_test_sample"][:15], class_idx=0)
    lime_fig, lime_exp = explainer.explain_instance_lime(p3["xai_test_sample"][0], class_idx=0)
    assert shap_fig is not None and lime_fig is not None and len(lime_exp) > 0
    print("[5/9] SHAP & LIME match Phase 3 XGBoost (Feature Set F, 83 encoded cols).")

    # 6. Feature Set F exclusion & order stability
    from data.student_data_generator import StudentDataGenerator, WEEKLY_HOURS_COLS, WEEKLY_LOGINS_COLS
    d5 = demo_csv.head(5).copy()
    wh5 = d5[WEEKLY_HOURS_COLS].to_numpy(dtype=float)
    tot5 = wh5.sum(axis=1, keepdims=True)
    wl5 = np.divide(wh5, tot5, out=np.full_like(wh5, 1.0 / 12.0), where=tot5 > 0) * d5[["LMS_Logins"]].to_numpy(dtype=float)
    for i, c in enumerate(WEEKLY_LOGINS_COLS):
        d5[c] = wl5[:, i]
    Xf = build_feature_set_f(StudentDataGenerator().engineer_features(d5.drop(columns=["Student_Name"])))
    assert "Risk_Indication_Index" not in Xf.columns and "Risk_Level" not in Xf.columns
    assert p3["ml_prep"].transform(Xf).shape[1] == p3["xai_background"].shape[1]
    print("[6/9] Feature alignment and leakage exclusion verified.")

    # 7. Missing / invalid input handling
    bad_df = demo_csv.head(2).copy()
    bad_df.loc[0, "Attendance_Rate"] = 250
    _, bad_errs = batch_validate(bad_df, edu_levels)
    assert bad_errs and "Attendance_Rate" in bad_errs[0]
    _, empty_errs = batch_validate(demo_csv.iloc[:0], edu_levels)
    assert empty_errs
    print("[7/9] Invalid and empty CSV error handling verified.")

    # 8. Rollback backups intact & production_metrics.json matches Phase 3 report
    assert os.path.isdir("backups/saved_phase1_backup")
    assert os.path.isdir("backups/saved_phase2_backup")
    pm = get_phase3_production_metrics()
    assert pm is not None and pm["winner_model"] == "Weighted Blend (ML+DL)"
    assert abs(pm["winner_independent_metrics"]["macro_f1"] - 0.74786) < 1e-4
    assert abs(pm["winner_independent_metrics"]["accuracy"] - 0.74500) < 1e-4
    print("[8/9] Rollback backups intact; production_metrics.json matches verified independent results.")

    # 9. Zero writes/training during full 10-page Streamlit navigation
    mtimes_before = {
        os.path.join(r, f): os.path.getmtime(os.path.join(r, f))
        for r, _, files in os.walk("models/saved/phase3_ensemble")
        for f in files
    }
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception, f"Startup exception: {at.exception}"
    for pid in ["overview", "students", "assessment", "classes", "early_warning",
                "bulk_assessment", "recommendations", "analytics_reports", "model_insights", "settings"]:
        at.session_state["active_page"] = pid
        at.run()
        assert not at.exception, f"Exception on {pid}: {at.exception}"
    mtimes_after = {
        os.path.join(r, f): os.path.getmtime(os.path.join(r, f))
        for r, _, files in os.walk("models/saved/phase3_ensemble")
        for f in files
    }
    assert mtimes_before == mtimes_after, "Artifacts modified during navigation!"
    print("[9/9] All 10 Streamlit pages passed with zero exceptions and zero training writes.")

    print("==========================================================")
    print(" ALL 9 FINAL PRODUCTION QA TESTS PASSED!")
    print("==========================================================")


if __name__ == "__main__":
    main()
