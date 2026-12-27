"""Comprehensive Phase 2 regression & integrity test suite for EduPredict."""

import io
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.split_utils import create_shared_split
from data.student_data_generator import POST_HOC_FEATURES, StudentDataGenerator
from models.dl_pipeline import (
    HybridCNNLSTM,
    MLPClassifier,
    StudentDataset,
    evaluate_dl_model,
    train_dl_model,
)
from models.explainers import XAIExplainer
from models.ml_pipeline import MLPipeline
from services.model_service import get_saved_artifacts_status, load_model_bundle, predict_single_student
from utils.batch_predictor import CATEGORIES, OPTIONAL, REQUIRED, WEEKS, predict as batch_predict, template_csv, validate as batch_validate


def run_all_tests():
    print("==========================================================")
    print(" EduPredict Phase 2 Comprehensive Test Suite")
    print("==========================================================")

    # 1. Synthetic dataset generation & reproducibility
    print("[1/9] Dataset generation & reproducibility...")
    g1 = StudentDataGenerator(seed=42)
    g2 = StudentDataGenerator(seed=42)
    df1 = g1.get_processed_dataset(500)
    df2 = g2.get_processed_dataset(500)
    assert df1.equals(df2), "Generator must be 100% deterministic for the same seed!"
    assert df1.isna().sum().sum() == 0, "Generated dataset must have zero missing values!"
    assert df1.duplicated().sum() == 0, "Generated dataset must have zero duplicates!"
    assert set(df1["Risk_Level"].unique()) == {"At Risk", "Average Performer", "High Performer"}
    print("      PASS")

    # 2. 50,000-row persisted CSV check
    print("[2/9] Persisted 50,000-row CSV verification...")
    csv_path = "data/generated/student_performance_50000.csv"
    assert os.path.isfile(csv_path), "50k CSV missing!"
    df50 = pd.read_csv(csv_path)
    assert len(df50) == 50000, f"Expected 50000 rows, got {len(df50)}"
    assert df50.isna().sum().sum() == 0
    assert df50.duplicated().sum() == 0
    print("      PASS")

    # 3. Feature engineering & target-label validity
    print("[3/9] Feature engineering & label validity...")
    for col in ["LMS_Efficiency_Score", "Consistency_Index", "LMS_Engagement_Rate", "Risk_Indication_Index"]:
        assert col in df1.columns, f"Missing engineered col: {col}"
    assert df1["Consistency_Index"].between(0, 1).all()
    # SES should not strongly determine class
    ses_rates = pd.crosstab(df50["Socioeconomic_Status"], df50["Risk_Level"], normalize="index")
    max_ses_gap = (ses_rates.max(axis=0) - ses_rates.min(axis=0)).max()
    assert max_ses_gap < 0.05, f"Unexpected SES bias: max gap={max_ses_gap:.4f}"
    print(f"      PASS (max SES class-rate gap = {max_ses_gap:.4f})")

    # 4. Shared split & leakage prevention
    print("[4/9] Shared stratified split & zero overlap...")
    splits = create_shared_split(df1, test_size=0.2, val_size_of_train=0.125, random_state=42)
    assert len(set(splits["train_full_idx"]) & set(splits["test_idx"])) == 0
    assert len(set(splits["dl_train_idx"]) & set(splits["dl_val_idx"])) == 0
    assert len(set(splits["dl_val_idx"]) & set(splits["test_idx"])) == 0
    print("      PASS")

    # 5. Preprocessor fitting & val/test refusal without fitted preprocessor
    print("[5/9] Strict DL preprocessing (no val/test refit fallback)...")
    try:
        StudentDataset(df1.iloc[splits["dl_val_idx"]], None, is_train=False)
        raise AssertionError("Should have raised ValueError when preprocessor=None on val!")
    except ValueError:
        pass
    train_ds = StudentDataset(df1.iloc[splits["dl_train_idx"]], None, is_train=True, exclude_features=POST_HOC_FEATURES)
    val_ds = StudentDataset(
        df1.iloc[splits["dl_val_idx"]],
        train_ds.tabular_preprocessor,
        is_train=False,
        seq_scaler=train_ds.seq_scaler,
        exclude_features=POST_HOC_FEATURES,
    )
    assert train_ds.tabular_features.shape[1] == val_ds.tabular_features.shape[1]
    assert np.allclose(train_ds.seq_scaler["mean"], val_ds.seq_scaler["mean"])
    assert "Risk_Indication_Index" not in train_ds.num_cols, "Post-hoc feature must be excluded from DL inputs!"
    print("      PASS")

    # 6. ML pipeline leakage exclusion & metrics completeness
    print("[6/9] ML pipeline feature exclusion & metrics...")
    ml_pipe = MLPipeline(df1, exclude_features=POST_HOC_FEATURES, random_state=42)
    _, _, X_tr, X_te, y_tr, y_te = ml_pipe.preprocess_data(splits["train_full_idx"], splits["test_idx"])
    assert "Risk_Indication_Index" not in ml_pipe.feature_names, "Post-hoc feature leaked into ML!"
    ml_pipe.train_models(X_tr, X_te, y_tr, y_te)
    lb = ml_pipe.compile_leaderboard()
    assert len(lb) == 7
    for req_col in ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1", "ROC-AUC"]:
        assert req_col in lb.columns
    print("      PASS")

    # 7. DL checkpoint separation
    print("[7/9] DL checkpoint separation...")
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        mlp_ckpt = os.path.join(tmpdir, "mlp", "best_model.pt")
        hyb_ckpt = os.path.join(tmpdir, "hybrid", "best_model.pt")
        tdl = DataLoader(train_ds, batch_size=32, shuffle=True)
        vdl = DataLoader(val_ds, batch_size=32, shuffle=False)
        dim = train_ds.tabular_features.shape[1]
        h1 = train_dl_model(MLPClassifier(dim), tdl, vdl, epochs=2, checkpoint_path=mlp_ckpt)
        h2 = train_dl_model(HybridCNNLSTM(dim), tdl, vdl, epochs=2, checkpoint_path=hyb_ckpt)
        assert os.path.isfile(mlp_ckpt) and os.path.isfile(hyb_ckpt)
        assert h1["checkpoint_path"] != h2["checkpoint_path"]
        assert os.path.getsize(mlp_ckpt) != os.path.getsize(hyb_ckpt)
    print("      PASS")

    # 8. Saved Phase 2 artifacts, persistence, prediction consistency & XAI
    print("[8/9] Saved artifacts, prediction consistency & SHAP/LIME...")
    status = get_saved_artifacts_status()
    assert status["ml_ready"] and status["dl_ready"], f"Models not ready: {status}"
    assert os.path.isfile("models/saved/mlp/best_model.pt")
    assert os.path.isfile("models/saved/hybrid_cnn_lstm/best_model.pt")
    assert os.path.isfile("models/saved/dl_seq_scaler.pkl")
    bundle = load_model_bundle(include_legacy=True)
    assert bundle["dl_seq_scaler"] is not None

    sample_row = {
        "Gender": "Female", "Parental_Education": "Bachelor Degree", "Socioeconomic_Status": "Medium", "Age": 21,
        "Attendance_Rate": 91.0, "Study_Hours_Per_Week": 16.0, "Past_Midterm_Score": 84.0, "Quiz_Average": 87.0,
        "LMS_Logins": 78, "Forum_Posts": 6, "Resource_Access_Frequency": 180, "Assignment_Submission_Delay": -1.5,
    }
    res1 = predict_single_student(sample_row, [16.0] * 12, [6.5] * 12, bundle)
    res2 = predict_single_student(sample_row, [16.0] * 12, [6.5] * 12, bundle)
    assert res1["predicted_class"] == res2["predicted_class"]
    assert np.allclose(res1["probabilities"], res2["probabilities"], atol=1e-5)

    # SHAP global check
    tree_name = "Gradient Boosting (XGBoost)" if "Gradient Boosting (XGBoost)" in bundle["ml_pipeline"].models else "Random Forest"
    xai = XAIExplainer(bundle["ml_pipeline"].models[tree_name], bundle["X_train_proc"], bundle["ml_pipeline"].feature_names)
    shap_fig, _ = xai.get_shap_global_plot(bundle["X_test_proc"][:20], class_idx=0)
    assert shap_fig is not None

    # Bulk CSV check with fitted seq_scaler
    edu = sorted(df50["Parental_Education"].unique().tolist())
    raw_csv = pd.read_csv(io.StringIO(template_csv()))
    clean_csv, errs = batch_validate(raw_csv, edu)
    assert not errs, f"Bulk template validation error: {errs}"
    bp = batch_predict(clean_csv[["Student_Name", *CATEGORIES, *REQUIRED, *OPTIONAL, *WEEKS]], bundle["hybrid_model"], bundle["dl_preprocessor"], seq_scaler=bundle["dl_seq_scaler"])
    assert bp.shape == (2, 3) and np.allclose(bp.sum(axis=1), 1.0, atol=1e-4)
    print(f"      PASS (single pred={res1['predicted_class']} {res1['confidence_pct']:.1f}%, exp={bundle['experiment_id']})")

    # 9. Streamlit AppTest regression across all 10 pages
    print("[9/9] Streamlit 10-page regression via AppTest...")
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception, f"Startup exception: {at.exception}"
    for pid in ["overview", "students", "assessment", "classes", "early_warning", "bulk_assessment", "recommendations", "analytics_reports", "model_insights", "settings"]:
        at.session_state["active_page"] = pid
        at.run()
        assert not at.exception, f"Exception on {pid}: {at.exception}"
    print("      PASS (all 10 pages clean)")
    print("==========================================================")
    print(" ALL 9 PHASE 2 TEST SUITES PASSED!")
    print("==========================================================")


if __name__ == "__main__":
    run_all_tests()
