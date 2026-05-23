import os
import sys
import torch
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.student_data_generator import StudentDataGenerator
from models.ml_pipeline import MLPipeline
from models.dl_pipeline import StudentDataset, MLPClassifier, HybridCNNLSTM, train_dl_model, evaluate_dl_model
from models.explainers import XAIExplainer
from utils.recommendations import RecommendationEngine
from utils.report_generator import AcademicReportGenerator

def test_pipeline():
    print("==================================================")
    print(" EduPredict System Verification Pipeline Running")
    print("==================================================")
    
    # 1. Test Dataset Generation
    print("[1/5] Testing Student Data Generation & Feature Engineering...")
    generator = StudentDataGenerator(seed=42)
    df = generator.get_processed_dataset(150)
    assert df is not None, "Failed to generate dataset."
    assert df.shape[0] == 150, f"Expected 150 records, got {df.shape[0]}"
    assert 'LMS_Efficiency_Score' in df.columns, "Feature engineering failed to append LMS_Efficiency_Score."
    assert 'Consistency_Index' in df.columns, "Feature engineering failed to append Consistency_Index."
    print("      SUCCESS: Generated student logs + engineered variables.")
    
    # 2. Test ML Pipeline
    print("[2/5] Testing Traditional ML Pipeline (AutoML Benchmarks)...")
    ml_pipeline = MLPipeline(df)
    X_train, X_test, X_train_proc, X_test_proc, y_train, y_test = ml_pipeline.preprocess_data()
    assert X_train_proc.shape[0] == 120, "Training set split failed."
    assert X_test_proc.shape[0] == 30, "Testing set split failed."
    
    ml_pipeline.train_models(X_train_proc, X_test_proc, y_train, y_test)
    leaderboard = ml_pipeline.compile_leaderboard()
    assert len(ml_pipeline.models) == 7, f"Expected 7 models, got {len(ml_pipeline.models)}"
    print("      SUCCESS: Trained 7 traditional classifiers.")
    print("      Best ML Model: ", leaderboard.iloc[0]['Model Name'])
    
    # 3. Test DL Pipeline (PyTorch)
    print("[3/5] Testing Deep Learning Pipeline (PyTorch MLP & Hybrid)...")
    from torch.utils.data import DataLoader
    
    # Dataset and DataLoader
    train_ds = StudentDataset(df.iloc[:120], None, is_train=True)
    val_ds = StudentDataset(df.iloc[120:], train_ds.tabular_preprocessor, is_train=False)
    
    # MLP Dimension
    tabular_dim = train_ds.tabular_features.shape[1]
    mlp_model = MLPClassifier(input_dim=tabular_dim)
    hybrid_model = HybridCNNLSTM(tabular_dim=tabular_dim)
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    # Run a quick training cycle
    history = train_dl_model(hybrid_model, train_loader, val_loader, epochs=3, lr=0.01)
    assert 'train_loss' in history, "Hybrid training failed to track training loss."
    print("      SUCCESS: Hybrid CNN-LSTM sequence-tabular network forward-pass & training verified.")
    
    # 4. Test Explainable AI (SHAP & LIME)
    print("[4/5] Testing Explainable AI Engine...")
    rf_model = ml_pipeline.models['Random Forest']
    xai = XAIExplainer(rf_model, X_train_proc, ml_pipeline.feature_names)
    
    fig_shap, shap_vals = xai.get_shap_global_plot(X_test_proc[:10], class_idx=0)
    assert fig_shap is not None, "SHAP global plot generation failed."
    
    # Local explanation
    fig_lime, lime_exp = xai.explain_instance_lime(X_test_proc[0], class_idx=0)
    assert fig_lime is not None, "LIME local plot generation failed."
    print("      SUCCESS: SHAP and LIME visualizations compile correctly.")
    
    # 5. Test Reports & Recommendations
    print("[5/5] Testing Recommendations & Reports...")
    rec_engine = RecommendationEngine()
    student_dict = df.iloc[0].to_dict()
    recommendations = rec_engine.generate_interventions(student_dict, lime_exp)
    
    assert len(recommendations['interventions']) > 0, "No interventions generated."
    
    html_report = AcademicReportGenerator.generate_html_report(
        student_id="42",
        features=student_dict,
        prediction="At Risk",
        probabilities=[0.8, 0.15, 0.05],
        explanation_list=lime_exp,
        recommendations=recommendations
    )
    assert "Academic Evaluation Report" in html_report, "HTML report compilation failed."
    print("      SUCCESS: Intervention engine and report generators are fully functional.")
    
    print("==================================================")
    print(" *** ALL SANITY CHECKS PASSED. SYSTEM READY TO RUN! *** ")
    print("==================================================")

if __name__ == '__main__':
    test_pipeline()
