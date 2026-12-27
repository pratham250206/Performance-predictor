"""
EduPredict Phase 2 — Reproducible End-to-End Experiment Runner.

Executes:
1. 50,000-record synthetic dataset generation/loading & validation report.
2. Shared deterministic stratified train/val/test splitting (zero overlap, untouched test set).
3. 5-fold StratifiedKFold RandomizedSearchCV tuning & evaluation for all 7 ML models.
4. Leakage-free PyTorch training (isolated checkpoints, training-only scalers, early stopping,
   LR scheduling) & evaluation for Dense MLP and Hybrid CNN-LSTM.
5. Saves complete experiment bundle under experiments/<experiment_id>/ including charts.
6. Promotes trained artifacts & ui_metadata.json to models/saved/ for dashboard serving.
"""

import datetime
import json
import os
import pickle
import shutil
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.split_utils import create_shared_split, save_split_metadata
from data.student_data_generator import POST_HOC_FEATURES, StudentDataGenerator
from models.dl_pipeline import (
    HybridCNNLSTM,
    MLPClassifier,
    StudentDataset,
    compute_class_weights,
    evaluate_dl_model,
    get_device,
    set_torch_seed,
    train_dl_model,
)
from models.ml_pipeline import MLPipeline, compute_classification_metrics

CLASS_NAMES = ["At Risk", "Average Performer", "High Performer"]
CLASS_COLORS = ["#DC2626", "#D97706", "#059669"]


def _serialize_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, float)):
            out[k] = None if np.isnan(v) else float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _generate_charts(
    df: pd.DataFrame,
    all_metrics: Dict[str, Dict[str, Any]],
    dl_histories: Dict[str, Dict[str, Any]],
    feature_importance: List[Dict[str, Any]],
    charts_dir: str,
) -> List[str]:
    os.makedirs(charts_dir, exist_ok=True)
    cm_dir = os.path.join(charts_dir, "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    saved = []

    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "font.size": 10,
    })

    # 1. Class Distribution
    counts = df["Risk_Level"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(counts.index, counts.values, color=CLASS_COLORS, width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + len(df) * 0.01, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Student Performance Class Distribution (50,000 Records)", fontweight="bold", pad=12)
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    p = os.path.join(charts_dir, "class_distribution.png")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # Sort models by Macro F1
    sorted_names = sorted(all_metrics.keys(), key=lambda n: all_metrics[n]["Macro F1"])

    # 2. Accuracy Comparison
    fig, ax = plt.subplots(figsize=(9, 5.2))
    accs = [all_metrics[n]["Accuracy"] * 100 for n in sorted_names]
    colors = ["#059669" if "CNN-LSTM" in n or "MLP" in n else "#2563EB" for n in sorted_names]
    bars = ax.barh(sorted_names, accs, color=colors, height=0.62)
    for b, v in zip(bars, accs):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 102)
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_title("Model Accuracy Comparison (Untouched 10,000-Row Test Set)", fontweight="bold", pad=10)
    ax.grid(axis="y", visible=False)
    p = os.path.join(charts_dir, "model_accuracy_comparison.png")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 3. Macro F1 Comparison
    fig, ax = plt.subplots(figsize=(9, 5.2))
    f1s = [all_metrics[n]["Macro F1"] * 100 for n in sorted_names]
    bars = ax.barh(sorted_names, f1s, color=colors, height=0.62)
    for b, v in zip(bars, f1s):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 102)
    ax.set_xlabel("Test Macro F1 (%)")
    ax.set_title("Model Macro F1 Comparison (Untouched 10,000-Row Test Set)", fontweight="bold", pad=10)
    ax.grid(axis="y", visible=False)
    p = os.path.join(charts_dir, "model_macro_f1_comparison.png")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 4. Individual Confusion Matrices + Grid
    for name, m in all_metrics.items():
        cm = np.array(m["Confusion Matrix"])
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        thresh = cm.max() / 2.0
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "#0F172A", fontweight="bold")
        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Actual Category")
        ax.set_title(f"Confusion Matrix — {name}", fontweight="bold", pad=10)
        ax.grid(False)
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        cp = os.path.join(cm_dir, f"{safe}.png")
        fig.tight_layout()
        fig.savefig(cp, dpi=140)
        plt.close(fig)
        saved.append(cp)

    # Combined 3x3 grid
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.5))
    for ax, (name, m) in zip(axes.flat, all_metrics.items()):
        cm = np.array(m["Confusion Matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(["At Risk", "Avg", "High"], fontsize=8)
        ax.set_yticklabels(["At Risk", "Avg", "High"], fontsize=8)
        thresh = cm.max() / 2.0
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thresh else "#0F172A", fontweight="bold")
        ax.grid(False)
    for ax in axes.flat[len(all_metrics):]:
        ax.axis("off")
    fig.suptitle("Confusion Matrices — All 9 Models (Untouched Test Set)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    gp = os.path.join(charts_dir, "all_confusion_matrices.png")
    fig.savefig(gp, dpi=140)
    plt.close(fig)
    saved.append(gp)

    # 5. DL Training & Validation Loss/Accuracy Curves
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for col_idx, (label, key) in enumerate([("Dense MLP (PyTorch)", "mlp"), ("Hybrid CNN-LSTM (PyTorch)", "hybrid")]):
        h = dl_histories[key]
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0, col_idx].plot(ep, h["train_loss"], label="Train Loss", color="#2563EB", lw=2)
        axes[0, col_idx].plot(ep, h["val_loss"], label="Val Loss", color="#D97706", lw=2, ls="--")
        axes[0, col_idx].set_title(f"{label} — Loss")
        axes[0, col_idx].set_xlabel("Epoch")
        axes[0, col_idx].set_ylabel("Cross-Entropy Loss")
        axes[0, col_idx].legend()

        axes[1, col_idx].plot(ep, [a * 100 for a in h["train_acc"]], label="Train Acc", color="#2563EB", lw=2)
        axes[1, col_idx].plot(ep, [a * 100 for a in h["val_acc"]], label="Val Acc", color="#059669", lw=2, ls="--")
        axes[1, col_idx].set_title(f"{label} — Accuracy (%)")
        axes[1, col_idx].set_xlabel("Epoch")
        axes[1, col_idx].set_ylabel("Accuracy (%)")
        axes[1, col_idx].legend()
    fig.suptitle("Deep Learning Training & Validation Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    dlp = os.path.join(charts_dir, "dl_training_curves.png")
    fig.savefig(dlp, dpi=150)
    plt.close(fig)
    saved.append(dlp)

    # 6. Feature Importance (top 18 from best tree model)
    if feature_importance:
        top = feature_importance[:18][::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh([x["feature"] for x in top], [x["importance"] for x in top], color="#2563EB", height=0.68)
        ax.set_xlabel("Importance Score")
        ax.set_title("Top 18 Feature Importances (Best Tree-Based Model)", fontweight="bold", pad=10)
        ax.grid(axis="y", visible=False)
        fip = os.path.join(charts_dir, "feature_importance.png")
        fig.tight_layout()
        fig.savefig(fip, dpi=150)
        plt.close(fig)
        saved.append(fip)

    # 7. Multiclass ROC Curves (At Risk class One-vs-Rest comparison across top models)
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Chance")
    palette = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0891B2", "#64748B", "#BE185D", "#4F46E5"]
    for idx, (name, m) in enumerate(sorted(all_metrics.items(), key=lambda kv: kv[1].get("ROC-AUC") or 0, reverse=True)):
        rc = (m.get("ROC Curves") or {}).get("At Risk")
        if rc:
            auc = m.get("ROC-AUC")
            lbl = f"{name} (Macro AUC={auc:.3f})" if auc is not None else name
            ax.plot(rc["fpr"], rc["tpr"], color=palette[idx % len(palette)], lw=1.7, label=lbl)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — 'At Risk' (One-vs-Rest, Untouched Test Set)", fontweight="bold", pad=10)
    ax.legend(fontsize=8, loc="lower right")
    rp = os.path.join(charts_dir, "roc_curves.png")
    fig.tight_layout()
    fig.savefig(rp, dpi=150)
    plt.close(fig)
    saved.append(rp)

    return saved


def run_phase2_experiment(
    num_students: int = 50000,
    seed: int = 42,
    cv_folds: int = 5,
    dl_epochs: int = 35,
    dl_batch_size: int = 256,
) -> Dict[str, Any]:
    t_overall = time.time()
    exp_id = f"exp_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = os.path.join("experiments", exp_id)
    charts_dir = os.path.join(exp_dir, "charts")
    os.makedirs(exp_dir, exist_ok=True)
    print(f"============================================================")
    print(f" EduPredict Phase 2 Experiment: {exp_id}")
    print(f"============================================================")

    # 1. Generate or load 50,000-record dataset
    csv_path = "data/generated/student_performance_50000.csv"
    meta_path = "data/generated/dataset_metadata.json"
    gen = StudentDataGenerator(seed=seed)
    if os.path.isfile(csv_path) and os.path.isfile(meta_path):
        print(f"[1/6] Loading verified dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            dataset_meta = json.load(f)
    else:
        print(f"[1/6] Generating {num_students:,}-record dataset...")
        df, dataset_meta = gen.generate_and_save_dataset(num_students, csv_path, meta_path)

    assert len(df) == num_students, f"Expected {num_students} rows, got {len(df)}"
    with open(os.path.join(exp_dir, "dataset_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(dataset_meta, f, indent=2)

    # 2. Shared deterministic stratified split
    print("[2/6] Creating shared stratified 80/20 split (with 70/10 DL train/val inside 80%)...")
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=seed)
    save_split_metadata(splits, df, exp_dir)
    train_full_idx = splits["train_full_idx"]
    test_idx = splits["test_idx"]
    dl_train_idx = splits["dl_train_idx"]
    dl_val_idx = splits["dl_val_idx"]
    print(f"      train_full={len(train_full_idx):,}, test={len(test_idx):,} | dl_train={len(dl_train_idx):,}, dl_val={len(dl_val_idx):,}")

    # 3. ML Pipeline: 5-fold StratifiedKFold RandomizedSearchCV tuning & evaluation
    print("[3/6] Tuning & evaluating 7 traditional ML models (5-fold Stratified CV)...")
    ml_pipe = MLPipeline(df, exclude_features=POST_HOC_FEATURES, random_state=seed)
    X_train_df, X_test_df, _, X_test_proc, y_train, y_test = ml_pipe.preprocess_data(
        train_idx=train_full_idx, test_idx=test_idx
    )
    ml_pipe.tune_and_train_models(
        X_train_df=X_train_df,
        X_test_df=X_test_df,
        y_train=y_train,
        y_test=y_test,
        cv_folds=cv_folds,
        svm_max_train_samples=10000,
        knn_tune_samples=15000,
        rf_xgb_tune_samples=20000,
    )
    ml_lb = ml_pipe.compile_leaderboard()
    print(ml_lb[["Model Name", "Accuracy", "Macro F1", "Weighted F1", "ROC-AUC", "CV Macro F1"]].to_string(index=False))

    ml_models_dir = os.path.join(exp_dir, "models", "ml")
    ml_pipe.save_pipeline(ml_models_dir)

    # Extract feature importance (prefer XGBoost or Random Forest)
    feature_importance: List[Dict[str, Any]] = []
    for fi_model in ["Gradient Boosting (XGBoost)", "Random Forest"]:
        if fi_model in ml_pipe.models and hasattr(ml_pipe.models[fi_model], "feature_importances_"):
            imps = ml_pipe.models[fi_model].feature_importances_
            pairs = sorted(zip(ml_pipe.feature_names, imps), key=lambda kv: kv[1], reverse=True)
            feature_importance = [{"feature": k, "importance": float(v), "source_model": fi_model} for k, v in pairs]
            break

    # 4. Deep Learning Pipeline: isolated checkpoints & training-only scalers
    device = get_device()
    print(f"[4/6] Training Dense MLP and Hybrid CNN-LSTM on {device}...")
    set_torch_seed(seed)

    train_ds = StudentDataset(df.iloc[dl_train_idx], None, is_train=True, exclude_features=POST_HOC_FEATURES)
    val_ds = StudentDataset(
        df.iloc[dl_val_idx],
        train_ds.tabular_preprocessor,
        is_train=False,
        seq_scaler=train_ds.seq_scaler,
        exclude_features=POST_HOC_FEATURES,
    )
    test_ds = StudentDataset(
        df.iloc[test_idx],
        train_ds.tabular_preprocessor,
        is_train=False,
        seq_scaler=train_ds.seq_scaler,
        exclude_features=POST_HOC_FEATURES,
    )

    train_loader = DataLoader(train_ds, batch_size=dl_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=dl_batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=dl_batch_size * 2, shuffle=False)

    tabular_dim = int(train_ds.tabular_features.shape[1])
    cw = compute_class_weights(train_ds.y, num_classes=3)

    # Save DL preprocessors
    dl_dir = os.path.join(exp_dir, "models", "dl")
    mlp_ckpt = os.path.join(dl_dir, "mlp", "best_model.pt")
    hybrid_ckpt = os.path.join(dl_dir, "hybrid_cnn_lstm", "best_model.pt")
    os.makedirs(os.path.dirname(mlp_ckpt), exist_ok=True)
    os.makedirs(os.path.dirname(hybrid_ckpt), exist_ok=True)

    with open(os.path.join(dl_dir, "dl_preprocessor.pkl"), "wb") as f:
        pickle.dump(train_ds.tabular_preprocessor, f)
    with open(os.path.join(dl_dir, "dl_seq_scaler.pkl"), "wb") as f:
        pickle.dump(train_ds.seq_scaler, f)

    # Train Dense MLP
    mlp_model = MLPClassifier(input_dim=tabular_dim, hidden_dims=(128, 64), dropout=0.25)
    mlp_history = train_dl_model(
        mlp_model, train_loader, val_loader,
        epochs=dl_epochs, lr=1.5e-3, weight_decay=2e-4, patience=7,
        checkpoint_path=mlp_ckpt, class_weights=None, seed=seed, device=device,
    )
    ti0 = time.time()
    yt_m, yp_m, ypr_m = evaluate_dl_model(mlp_model, test_loader, device=device)
    inf_m = time.time() - ti0
    mlp_metrics = compute_classification_metrics(
        yt_m, yp_m, ypr_m, CLASS_NAMES,
        train_time=mlp_history["training_time_s"], inference_time=inf_m,
    )
    mlp_metrics["Best Epoch"] = mlp_history["best_epoch"]
    mlp_metrics["Epochs Trained"] = len(mlp_history["train_loss"])
    mlp_metrics["Best Val Loss"] = mlp_history["best_val_loss"]
    mlp_metrics["Best Val Accuracy"] = float(max(mlp_history["val_acc"]))
    mlp_metrics["Best Params"] = {"hidden_dims": [128, 64], "dropout": 0.25, "lr": 1.5e-3, "weight_decay": 2e-4, "batch_size": dl_batch_size, "class_weighted": False}
    print(f"      MLP        -> Test Acc={mlp_metrics['Accuracy']:.4f}, Macro F1={mlp_metrics['Macro F1']:.4f}, AUC={mlp_metrics['ROC-AUC']:.4f}, BestEp={mlp_history['best_epoch']}")

    # Train Hybrid CNN-LSTM (uses natural loss weights; store class weights note)
    hybrid_model = HybridCNNLSTM(tabular_dim=tabular_dim, sequence_length=12, seq_channels=2, hidden_lstm=64, dropout=0.2)
    hybrid_history = train_dl_model(
        hybrid_model, train_loader, val_loader,
        epochs=dl_epochs, lr=1.5e-3, weight_decay=2e-4, patience=7,
        checkpoint_path=hybrid_ckpt, class_weights=None, seed=seed, device=device,
    )
    ti0 = time.time()
    yt_h, yp_h, ypr_h = evaluate_dl_model(hybrid_model, test_loader, device=device)
    inf_h = time.time() - ti0
    hybrid_metrics = compute_classification_metrics(
        yt_h, yp_h, ypr_h, CLASS_NAMES,
        train_time=hybrid_history["training_time_s"], inference_time=inf_h,
    )
    hybrid_metrics["Best Epoch"] = hybrid_history["best_epoch"]
    hybrid_metrics["Epochs Trained"] = len(hybrid_history["train_loss"])
    hybrid_metrics["Best Val Loss"] = hybrid_history["best_val_loss"]
    hybrid_metrics["Best Val Accuracy"] = float(max(hybrid_history["val_acc"]))
    hybrid_metrics["Best Params"] = {"conv_channels": [32, 48], "hidden_lstm": 64, "dropout": 0.2, "lr": 1.5e-3, "weight_decay": 2e-4, "batch_size": dl_batch_size, "class_weighted": False}
    print(f"      CNN-LSTM   -> Test Acc={hybrid_metrics['Accuracy']:.4f}, Macro F1={hybrid_metrics['Macro F1']:.4f}, AUC={hybrid_metrics['ROC-AUC']:.4f}, BestEp={hybrid_history['best_epoch']}")

    # Confirm checkpoints are genuinely distinct files
    assert os.path.abspath(mlp_ckpt) != os.path.abspath(hybrid_ckpt)

    # 5. Compile unified leaderboard, save reports & charts
    print("[5/6] Generating leaderboard, JSON reports, and charts...")
    all_metrics_raw: Dict[str, Dict[str, Any]] = {**ml_pipe.metrics}
    all_metrics_raw["Dense MLP (PyTorch)"] = mlp_metrics
    all_metrics_raw["Hybrid CNN-LSTM (PyTorch)"] = hybrid_metrics

    dl_histories = {"mlp": mlp_history, "hybrid": hybrid_history}
    chart_paths = _generate_charts(df, all_metrics_raw, dl_histories, feature_importance, charts_dir)

    combined_rows = []
    for name, m in all_metrics_raw.items():
        family = "Deep Learning" if "PyTorch" in name else "Machine Learning"
        combined_rows.append({
            "Model Name": name,
            "Family": family,
            "Accuracy": float(m["Accuracy"]),
            "Macro Precision": float(m["Macro Precision"]),
            "Macro Recall": float(m["Macro Recall"]),
            "Macro F1": float(m["Macro F1"]),
            "Weighted Precision": float(m["Weighted Precision"]),
            "Weighted Recall": float(m["Weighted Recall"]),
            "Weighted F1": float(m["Weighted F1"]),
            "ROC-AUC": float(m["ROC-AUC"]) if m.get("ROC-AUC") is not None else None,
            "Training Time (s)": float(m["Training Time (s)"]) if m.get("Training Time (s)") is not None else None,
            "Inference Time (s)": float(m["Inference Time (s)"]) if m.get("Inference Time (s)") is not None else None,
            "CV Macro F1": float(m["CV Macro F1"]) if m.get("CV Macro F1") is not None else None,
        })
    combined_lb = pd.DataFrame(combined_rows).sort_values(["Macro F1", "Accuracy"], ascending=False).reset_index(drop=True)
    combined_lb.to_csv(os.path.join(exp_dir, "leaderboard.csv"), index=False)

    best_model_name = str(combined_lb.iloc[0]["Model Name"])
    best_model_summary = {
        "model_name": best_model_name,
        "metrics": _serialize_metrics(all_metrics_raw[best_model_name]),
        "best_params": all_metrics_raw[best_model_name].get("Best Params", {}),
    }

    # Build dashboard-compatible ui_metadata.json
    ui_metadata = {
        "experiment_id": exp_id,
        "experiment_dir": exp_dir,
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset_size": int(len(df)),
        "dataset_path": csv_path,
        "excluded_features": POST_HOC_FEATURES,
        "best_model_name": best_model_name,
        "ml_split": f"{len(train_full_idx):,} train / {len(test_idx):,} untouched test (80/20 stratified, seed={seed}, {cv_folds}-fold CV inside train)",
        "ml_metrics": {k: _serialize_metrics(v) for k, v in ml_pipe.metrics.items()},
        "ml_cv_scores": ml_pipe.cv_scores,
        "ml_best_params": ml_pipe.best_params,
        "feature_importance": feature_importance,
        "class_weights_reference": cw.tolist(),
        "dl": {
            "tabular_dim": tabular_dim,
            "epochs_configured": int(dl_epochs),
            "batch_size": int(dl_batch_size),
            "device": str(device),
            "split": f"{len(dl_train_idx):,} train / {len(dl_val_idx):,} val / {len(test_idx):,} untouched test (stratified, seed={seed})",
            "seq_scaling": "Standardized per channel using training split mean/std only",
            "seq_scaler": {
                "mean": train_ds.seq_scaler["mean"].tolist(),
                "std": train_ds.seq_scaler["std"].tolist(),
            },
            "hybrid_history": hybrid_history,
            "mlp_history": mlp_history,
            "hybrid_metrics": _serialize_metrics(hybrid_metrics),
            "mlp_metrics": _serialize_metrics(mlp_metrics),
        },
        "charts": chart_paths,
        "total_runtime_s": float(time.time() - t_overall),
    }

    with open(os.path.join(exp_dir, "experiment_report.json"), "w", encoding="utf-8") as f:
        json.dump(ui_metadata, f, indent=2)
    with open(os.path.join(exp_dir, "best_model_summary.json"), "w", encoding="utf-8") as f:
        json.dump(best_model_summary, f, indent=2)

    # 6. Promote artifacts to models/saved/ for live Streamlit serving
    print("[6/6] Promoting versioned artifacts to models/saved/...")
    os.makedirs("models/saved/mlp", exist_ok=True)
    os.makedirs("models/saved/hybrid_cnn_lstm", exist_ok=True)

    # Copy ML artifacts
    for fname in os.listdir(ml_models_dir):
        shutil.copy2(os.path.join(ml_models_dir, fname), os.path.join("models/saved", fname))

    # Copy DL isolated checkpoints + preprocessors (plus legacy top-level copy for safety)
    shutil.copy2(mlp_ckpt, "models/saved/mlp/best_model.pt")
    shutil.copy2(hybrid_ckpt, "models/saved/hybrid_cnn_lstm/best_model.pt")
    shutil.copy2(mlp_ckpt, "models/saved/mlp_model.pt")
    shutil.copy2(hybrid_ckpt, "models/saved/hybrid_model.pt")
    shutil.copy2(os.path.join(dl_dir, "dl_preprocessor.pkl"), "models/saved/dl_preprocessor.pkl")
    shutil.copy2(os.path.join(dl_dir, "dl_seq_scaler.pkl"), "models/saved/dl_seq_scaler.pkl")

    with open("models/saved/ui_metadata.json", "w", encoding="utf-8") as f:
        json.dump(ui_metadata, f, indent=2)

    print("============================================================")
    print(f" Experiment {exp_id} COMPLETE in {ui_metadata['total_runtime_s']:.1f}s")
    print(f" Best Model (Macro F1): {best_model_name} -> {combined_lb.iloc[0]['Macro F1']:.4f}")
    print("============================================================")
    print(combined_lb[["Model Name", "Family", "Accuracy", "Macro F1", "Weighted F1", "ROC-AUC"]].to_string(index=False))
    return ui_metadata


if __name__ == "__main__":
    run_phase2_experiment()
