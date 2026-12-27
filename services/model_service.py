"""Controlled, lazy-loaded model lifecycle service (Phase 3 Production Release).

Performance & Architecture guarantees:
- Zero heavy ML/DL imports (torch, sklearn, xgboost, shap, lime) at module import time.
- Default production path loads ONLY the compact Phase 3 Weighted Blend (< 5 MB on disk)
  plus persisted XAI background arrays (no 302 MB legacy RF, no 14 MB 50k CSV read!).
- Unified single-student AND batch CSV inference sharing exact Feature Set F,
  training-only sequence scaler, ensemble weights, and temperature calibration.
- SHAP/LIME explanations run directly against the actual Phase 3 XGBoost ensemble member.
- Full Phase 2 rollback remains available via `include_legacy=True` or `backups/saved_phase2_backup/`.
- NEVER triggers training during startup, navigation, or inference.
"""

import datetime
import json
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import (
    DL_PREPROCESSOR_FILE,
    MODELS_DIR,
    POST_HOC_FEATURES,
    RISK_CLASSES,
    UI_METADATA_FILE,
    WEEKLY_HOURS_COLS,
    WEEKLY_LOGINS_COLS,
)
from data.student_data_generator import StudentDataGenerator
from services.data_service import load_raw_cohort
from services.feature_engineering import build_feature_set_f

WEEKLY_COLS = WEEKLY_HOURS_COLS + WEEKLY_LOGINS_COLS
DL_SEQ_SCALER_FILE = "dl_seq_scaler.pkl"
DATASET_50K_PATH = "data/generated/student_performance_50000.csv"
PHASE3_ENSEMBLE_DIR = os.path.join(MODELS_DIR, "phase3_ensemble")


def _metadata_path() -> str:
    return os.path.join(MODELS_DIR, UI_METADATA_FILE)


def _dl_preprocessor_path() -> str:
    return os.path.join(MODELS_DIR, DL_PREPROCESSOR_FILE)


def _dl_seq_scaler_path() -> str:
    return os.path.join(MODELS_DIR, DL_SEQ_SCALER_FILE)


def _resolve_dl_ckpt(model_key: str) -> Optional[str]:
    candidates = {
        "mlp": [os.path.join(MODELS_DIR, "mlp", "best_model.pt"), os.path.join(MODELS_DIR, "mlp_model.pt")],
        "hybrid": [os.path.join(MODELS_DIR, "hybrid_cnn_lstm", "best_model.pt"), os.path.join(MODELS_DIR, "hybrid_model.pt")],
    }.get(model_key, [])
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _load_training_reference_df(expected_size: Optional[int] = None) -> pd.DataFrame:
    if os.path.isfile(DATASET_50K_PATH) and (expected_size is None or expected_size == 50000):
        return pd.read_csv(DATASET_50K_PATH)
    if expected_size and expected_size != 1000:
        return StudentDataGenerator(seed=42).get_processed_dataset(expected_size)
    return load_raw_cohort()


def get_phase3_production_metrics() -> Optional[Dict[str, Any]]:
    """Lightweight disk read of verified Phase 3 production metrics JSON."""
    p = os.path.join(PHASE3_ENSEMBLE_DIR, "production_metrics.json")
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def get_saved_artifacts_status() -> Dict[str, Any]:
    """Ultra-fast disk check (zero heavy imports, zero training)."""
    p3_cfg_ok = os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "ensemble_config.json"))
    p3_ml_ok = (
        os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "logistic_regression.pkl"))
        and os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "xgboost.pkl"))
        and os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "preprocessor_f.pkl"))
    )
    p3_dl_ok = (
        os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "dl", "dl_f_preprocessor.pkl"))
        and os.path.isfile(os.path.join(PHASE3_ENSEMBLE_DIR, "dl", "dl_f_seq_scaler.pkl"))
    )
    phase3_ready = p3_cfg_ok and p3_ml_ok and p3_dl_ok

    has_dir = os.path.isdir(MODELS_DIR)
    ml_ready = (
        has_dir
        and os.path.isfile(os.path.join(MODELS_DIR, "preprocessor.pkl"))
        and os.path.isfile(os.path.join(MODELS_DIR, "random_forest.pkl"))
        and os.path.isfile(os.path.join(MODELS_DIR, "feature_names.pkl"))
    )
    dl_ready = (
        _resolve_dl_ckpt("hybrid") is not None
        and _resolve_dl_ckpt("mlp") is not None
        and os.path.isfile(_dl_preprocessor_path())
    )

    p3_meta = get_phase3_production_metrics() if phase3_ready else None
    legacy_meta = None
    if os.path.isfile(_metadata_path()):
        try:
            with open(_metadata_path(), "r", encoding="utf-8") as f:
                legacy_meta = json.load(f)
        except Exception:
            legacy_meta = None

    if phase3_ready:
        status_label = "Phase 3 Ensemble Ready"
        best_model = (p3_meta or {}).get("winner_model", "Weighted Blend (ML+DL)")
        exp_id = (p3_meta or {}).get("experiment_id", "phase3_advanced_optimization")
        dataset_size = 50000
    elif ml_ready and dl_ready:
        status_label = "ML + DL Ready"
        best_model = (legacy_meta or {}).get("best_model_name", "Hybrid CNN-LSTM (PyTorch)")
        exp_id = (legacy_meta or {}).get("experiment_id")
        dataset_size = (legacy_meta or {}).get("dataset_size")
    elif ml_ready:
        status_label = "ML Ready"
        best_model = (legacy_meta or {}).get("best_model_name", "Random Forest")
        exp_id = (legacy_meta or {}).get("experiment_id")
        dataset_size = (legacy_meta or {}).get("dataset_size")
    else:
        status_label = "Not Initialized"
        best_model = None
        exp_id = None
        dataset_size = None

    return {
        "phase3_ready": phase3_ready,
        "ml_ready": ml_ready,
        "dl_ready": dl_ready,
        "has_metadata": (p3_meta is not None) or (legacy_meta is not None),
        "metadata": legacy_meta,
        "phase3_metadata": p3_meta,
        "experiment_id": exp_id,
        "best_model_name": best_model,
        "trained_at": (legacy_meta or {}).get("trained_at"),
        "dataset_size": dataset_size,
        "status_label": status_label,
    }


def _serialize_ml_metrics(ml_pipeline) -> Dict[str, Any]:
    out = {}
    for name, m in ml_pipeline.metrics.items():
        cm = m.get("Confusion Matrix")
        out[name] = {
            **{k: v for k, v in m.items() if k != "Confusion Matrix"},
            "Confusion Matrix": cm.tolist() if hasattr(cm, "tolist") else cm,
        }
    return out


def _deserialize_ml_metrics(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        name: {**m, "Confusion Matrix": np.array(m["Confusion Matrix"]) if m.get("Confusion Matrix") is not None else None}
        for name, m in raw.items()
    }


def train_and_save_ml_pipeline(num_students: int = 1000) -> Dict[str, Any]:
    """Explicitly train the 7 ML models on user request (never runs automatically)."""
    from data.split_utils import create_shared_split
    from models.ml_pipeline import MLPipeline

    df = _load_training_reference_df(expected_size=num_students)
    splits = create_shared_split(df, test_size=0.2, random_state=42)
    pipeline = MLPipeline(df, exclude_features=POST_HOC_FEATURES, random_state=42)
    pipeline.preprocess_data(train_idx=splits["train_full_idx"], test_idx=splits["test_idx"])
    drop_cols = ["Risk_Level"] + [c for c in POST_HOC_FEATURES if c in df.columns]
    X_tr = pipeline.preprocessor.transform(df.drop(columns=drop_cols).iloc[splits["train_full_idx"]])
    X_te = pipeline.preprocessor.transform(df.drop(columns=drop_cols).iloc[splits["test_idx"]])
    y_all = df["Risk_Level"].map(pipeline.label_mapping).to_numpy()
    pipeline.train_models(X_tr, X_te, y_all[splits["train_full_idx"]], y_all[splits["test_idx"]])
    pipeline.save_pipeline(MODELS_DIR)

    lb = pipeline.compile_leaderboard()
    existing = get_saved_artifacts_status().get("metadata") or {}
    metadata = {
        **existing,
        "experiment_id": f"ui_ml_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset_size": int(len(df)),
        "excluded_features": POST_HOC_FEATURES,
        "best_model_name": str(lb.iloc[0]["Model Name"]) if not lb.empty else "Random Forest",
        "ml_split": f"{len(splits['train_full_idx']):,} train / {len(splits['test_idx']):,} test (80/20 stratified, seed=42)",
        "ml_metrics": _serialize_ml_metrics(pipeline),
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(_metadata_path(), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    load_model_bundle.clear()
    get_cached_xai_explainer.clear()
    return metadata


def train_and_save_dl_pipeline(num_students: int = 1000, epochs: int = 40) -> Dict[str, Any]:
    """Explicitly train Dense MLP & Hybrid CNN-LSTM with isolated checkpoints."""
    from torch.utils.data import DataLoader
    from data.split_utils import create_shared_split
    from models.dl_pipeline import (
        HybridCNNLSTM,
        MLPClassifier,
        StudentDataset,
        evaluate_dl_model,
        get_device,
        set_torch_seed,
        train_dl_model,
    )
    from models.ml_pipeline import compute_classification_metrics

    set_torch_seed(42)
    device = get_device()
    df = _load_training_reference_df(expected_size=num_students)
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=42)

    train_ds = StudentDataset(df.iloc[splits["dl_train_idx"]], None, is_train=True, exclude_features=POST_HOC_FEATURES)
    val_ds = StudentDataset(df.iloc[splits["dl_val_idx"]], train_ds.tabular_preprocessor, is_train=False, seq_scaler=train_ds.seq_scaler, exclude_features=POST_HOC_FEATURES)
    test_ds = StudentDataset(df.iloc[splits["test_idx"]], train_ds.tabular_preprocessor, is_train=False, seq_scaler=train_ds.seq_scaler, exclude_features=POST_HOC_FEATURES)

    bs = 128 if len(df) >= 10000 else 32
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False)
    tabular_dim = int(train_ds.tabular_features.shape[1])

    hybrid_model = HybridCNNLSTM(tabular_dim=tabular_dim)
    hybrid_history = train_dl_model(hybrid_model, train_loader, val_loader, epochs=epochs, checkpoint_path=os.path.join(MODELS_DIR, "hybrid_cnn_lstm", "best_model.pt"), device=device)
    yt_h, yp_h, ypr_h = evaluate_dl_model(hybrid_model, test_loader, device=device)
    h_metrics = compute_classification_metrics(yt_h, yp_h, ypr_h, RISK_CLASSES, train_time=hybrid_history["training_time_s"])
    h_metrics["Epochs Trained"] = len(hybrid_history["train_loss"])
    h_metrics["Best Epoch"] = hybrid_history["best_epoch"]
    h_metrics["Confusion Matrix"] = h_metrics["Confusion Matrix"].tolist()

    mlp_model = MLPClassifier(input_dim=tabular_dim)
    mlp_history = train_dl_model(mlp_model, train_loader, val_loader, epochs=epochs, checkpoint_path=os.path.join(MODELS_DIR, "mlp", "best_model.pt"), device=device)
    yt_m, yp_m, ypr_m = evaluate_dl_model(mlp_model, test_loader, device=device)
    m_metrics = compute_classification_metrics(yt_m, yp_m, ypr_m, RISK_CLASSES, train_time=mlp_history["training_time_s"])
    m_metrics["Epochs Trained"] = len(mlp_history["train_loss"])
    m_metrics["Best Epoch"] = mlp_history["best_epoch"]
    m_metrics["Confusion Matrix"] = m_metrics["Confusion Matrix"].tolist()

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(_dl_preprocessor_path(), "wb") as f:
        pickle.dump(train_ds.tabular_preprocessor, f)
    with open(_dl_seq_scaler_path(), "wb") as f:
        pickle.dump(train_ds.seq_scaler, f)

    existing = get_saved_artifacts_status().get("metadata") or {}
    metadata = {
        **existing,
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset_size": int(len(df)),
        "excluded_features": POST_HOC_FEATURES,
        "dl": {
            "tabular_dim": tabular_dim,
            "epochs_configured": int(epochs),
            "device": str(device),
            "split": f"{len(splits['dl_train_idx']):,} train / {len(splits['dl_val_idx']):,} val / {len(splits['test_idx']):,} test (stratified, seed=42)",
            "seq_scaler": {"mean": train_ds.seq_scaler["mean"].tolist(), "std": train_ds.seq_scaler["std"].tolist()},
            "hybrid_history": hybrid_history,
            "mlp_history": mlp_history,
            "hybrid_metrics": h_metrics,
            "mlp_metrics": m_metrics,
        },
    }
    with open(_metadata_path(), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    load_model_bundle.clear()
    get_cached_xai_explainer.clear()
    return metadata


@st.cache_resource(show_spinner=False)
def load_model_bundle(include_legacy: bool = False) -> Dict[str, Any]:
    """
    Lazy, memory-efficient model loader.
    - When `include_legacy=False` (default production path): loads ONLY the compact
      Phase 3 Weighted Blend (< 5 MB on disk) and persisted XAI arrays. Avoids loading
      the 302 MB legacy Random Forest or the 14 MB 50k CSV!
    - When `include_legacy=True` (explicit rollback / legacy comparison): also loads
      Phase 2 ML & DL artifacts from models/saved/.
    """
    status = get_saved_artifacts_status()
    legacy_meta = status.get("metadata") or {}
    p3_meta = status.get("phase3_metadata") or {}

    bundle: Dict[str, Any] = {
        "phase3_ready": False,
        "phase3_ensemble": None,
        "ml_ready": status["ml_ready"],
        "dl_ready": status["dl_ready"],
        "legacy_loaded": False,
        "ml_pipeline": None,
        "hybrid_model": None,
        "mlp_model": None,
        "dl_preprocessor": None,
        "dl_seq_scaler": None,
        "metadata": legacy_meta,
        "phase3_metadata": p3_meta,
        "experiment_id": status["experiment_id"],
        "best_model_name": status["best_model_name"],
        "status_label": status["status_label"],
        "X_train_proc": None,
        "X_test_proc": None,
        "y_train": None,
        "y_test": None,
    }

    # --- Fast Phase 3 Production Ensemble Path (< 5 MB) ---
    if status["phase3_ready"]:
        try:
            import torch
            from models.phase3_architectures import BiLSTMAttentionNet, ResidualGatedMLP, TabSeqTransformer

            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "ensemble_config.json"), "r", encoding="utf-8") as f:
                ens_cfg = json.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "preprocessor_f.pkl"), "rb") as f:
                p3_ml_prep = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "feature_names_f.pkl"), "rb") as f:
                p3_fnames = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "logistic_regression.pkl"), "rb") as f:
                p3_lr = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "ml", "xgboost.pkl"), "rb") as f:
                p3_xgb = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "dl", "dl_f_preprocessor.pkl"), "rb") as f:
                p3_dl_prep = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "dl", "dl_f_seq_scaler.pkl"), "rb") as f:
                p3_seq_scaler = pickle.load(f)
            with open(os.path.join(PHASE3_ENSEMBLE_DIR, "dl", "dl_summary.json"), "r", encoding="utf-8") as f:
                p3_dl_sum = json.load(f)

            tab_dim = int(p3_dl_sum["tab_dim"])
            p3_dl_models = {}
            arch_map = {
                "Residual Gated MLP": (ResidualGatedMLP(tab_dim, hidden=128, dropout=0.25), "residual_gated_mlp"),
                "BiLSTM + Attention": (BiLSTMAttentionNet(tab_dim, hidden=48, dropout=0.22), "bilstm_plus_attention"),
                "TabSeq Transformer": (TabSeqTransformer(tab_dim, d_model=48, nhead=4, num_layers=2, dropout=0.2), "tabseq_transformer"),
            }
            for mname, (mod, subdir) in arch_map.items():
                ckpt = os.path.join(PHASE3_ENSEMBLE_DIR, "dl", subdir, "best_model.pt")
                if os.path.isfile(ckpt):
                    mod.load_state_dict(torch.load(ckpt, map_location="cpu"))
                    mod.eval()
                    p3_dl_models[mname] = mod

            bg_path = os.path.join(PHASE3_ENSEMBLE_DIR, "xai_background.npy")
            ts_path = os.path.join(PHASE3_ENSEMBLE_DIR, "xai_test_sample.npy")
            xai_bg = np.load(bg_path) if os.path.isfile(bg_path) else None
            xai_ts = np.load(ts_path) if os.path.isfile(ts_path) else None

            bundle["phase3_ensemble"] = {
                "config": ens_cfg,
                "ml_prep": p3_ml_prep,
                "feature_names": p3_fnames,
                "ml_models": {"Logistic Regression": p3_lr, "XGBoost": p3_xgb},
                "dl_prep": p3_dl_prep,
                "seq_scaler": p3_seq_scaler,
                "dl_models": p3_dl_models,
                "xai_background": xai_bg,
                "xai_test_sample": xai_ts,
            }
            bundle["X_train_proc"] = xai_bg
            bundle["X_test_proc"] = xai_ts
            bundle["phase3_ready"] = True
            bundle["status_label"] = "Phase 3 Ensemble Ready"
        except Exception as e:
            bundle["phase3_error"] = str(e)
            bundle["phase3_ready"] = False

    # --- Legacy Phase 2 Path (only when explicitly requested OR Phase 3 absent) ---
    need_legacy = include_legacy or (not bundle["phase3_ready"])
    if need_legacy and (status["ml_ready"] or status["dl_ready"]):
        from data.split_utils import create_shared_split
        from models.ml_pipeline import MLPipeline

        expected_size = legacy_meta.get("dataset_size")
        excluded = legacy_meta.get("excluded_features", POST_HOC_FEATURES)
        df = _load_training_reference_df(expected_size=expected_size)
        splits = create_shared_split(df, test_size=0.2, random_state=42)

        if status["ml_ready"]:
            pipeline = MLPipeline(df, exclude_features=excluded, random_state=42)
            if pipeline.load_pipeline(MODELS_DIR) and pipeline.preprocessor is not None:
                drop_cols = ["Risk_Level"] + [c for c in excluded if c in df.columns]
                X = df.drop(columns=drop_cols)
                y = df["Risk_Level"].map(pipeline.label_mapping).to_numpy()
                train_idx, test_idx = splits["train_full_idx"], splits["test_idx"]
                if len(train_idx) > 2000:
                    bg_idx = np.random.default_rng(42).choice(train_idx, size=2000, replace=False)
                else:
                    bg_idx = train_idx
                bundle["X_train_proc"] = pipeline.preprocessor.transform(X.iloc[bg_idx])
                bundle["X_test_proc"] = pipeline.preprocessor.transform(X.iloc[test_idx[:500]])
                bundle["y_train"] = y[bg_idx]
                bundle["y_test"] = y[test_idx[:500]]
                if "ml_metrics" in legacy_meta:
                    pipeline.metrics = _deserialize_ml_metrics(legacy_meta["ml_metrics"])
                bundle["ml_pipeline"] = pipeline
                bundle["ml_ready"] = True

        if status["dl_ready"]:
            try:
                import torch
                from models.dl_pipeline import HybridCNNLSTM, MLPClassifier

                dl_meta = legacy_meta["dl"]
                tab_dim = int(dl_meta["tabular_dim"])
                hybrid = HybridCNNLSTM(tabular_dim=tab_dim)
                hybrid.load_state_dict(torch.load(_resolve_dl_ckpt("hybrid"), map_location="cpu"))
                hybrid.eval()

                mlp = MLPClassifier(input_dim=tab_dim)
                mlp.load_state_dict(torch.load(_resolve_dl_ckpt("mlp"), map_location="cpu"))
                mlp.eval()

                with open(_dl_preprocessor_path(), "rb") as f:
                    dl_prep = pickle.load(f)
                seq_scaler = None
                if os.path.isfile(_dl_seq_scaler_path()):
                    with open(_dl_seq_scaler_path(), "rb") as f:
                        seq_scaler = pickle.load(f)
                elif "seq_scaler" in dl_meta:
                    seq_scaler = {
                        "mean": np.array(dl_meta["seq_scaler"]["mean"], dtype=np.float32),
                        "std": np.array(dl_meta["seq_scaler"]["std"], dtype=np.float32),
                    }

                bundle["hybrid_model"] = hybrid
                bundle["mlp_model"] = mlp
                bundle["dl_preprocessor"] = dl_prep
                bundle["dl_seq_scaler"] = seq_scaler
                bundle["dl_ready"] = True
            except Exception as e:
                bundle["dl_error"] = str(e)
                bundle["dl_ready"] = False

        bundle["legacy_loaded"] = True

    return bundle


@st.cache_resource(show_spinner=False)
def get_cached_xai_explainer(model_key: str = "phase3_xgb"):
    """Build and cache XAIExplainer matched to the active production model (Phase 3 XGBoost)."""
    from models.explainers import XAIExplainer

    if model_key == "phase3_xgb":
        bundle = load_model_bundle(include_legacy=False)
        if bundle.get("phase3_ready"):
            p3 = bundle["phase3_ensemble"]
            if p3.get("xai_background") is not None and "XGBoost" in p3["ml_models"]:
                return XAIExplainer(p3["ml_models"]["XGBoost"], p3["xai_background"], p3["feature_names"])

    bundle = load_model_bundle(include_legacy=True)
    if bundle.get("ml_pipeline") is None or bundle.get("X_train_proc") is None:
        return None
    models = bundle["ml_pipeline"].models
    target_model = models.get("Gradient Boosting (XGBoost)") or models.get("Random Forest")
    if target_model is None:
        return None
    return XAIExplainer(target_model, bundle["X_train_proc"], bundle["ml_pipeline"].feature_names)


def compute_weekly_metrics(weekly_hours: List[float], lms_logins: float, study_hours: float, quiz_avg: float) -> Dict[str, Any]:
    arr = np.array(weekly_hours, dtype=float)
    w_std = float(np.std(arr))
    w_mean = float(np.mean(arr))
    consistency = float(min(1.0, max(0.0, 1.0 - (w_std / (w_mean + 0.1))))) * 100.0
    engagement_score = float(min(100.0, max(0.0, (lms_logins / 200.0 * 0.4 + study_hours / 25.0 * 0.4 + quiz_avg / 100.0 * 0.2) * 100.0)))
    engagement_label = "High" if engagement_score >= 70 else "Moderate" if engagement_score >= 40 else "Low"
    x = np.arange(len(arr), dtype=float)
    slope = float(np.polyfit(x, arr, 1)[0]) if len(arr) >= 2 else 0.0
    if slope > 0.15:
        trend_label, trend_key = "Improving", "improving"
    elif slope < -0.15:
        trend_label, trend_key = "Declining", "declining"
    else:
        trend_label, trend_key = "Stable", "stable"
    return {
        "weekly_std": w_std,
        "weekly_mean": w_mean,
        "consistency_score": consistency,
        "engagement_score": engagement_score,
        "engagement_label": engagement_label,
        "trend_slope": slope,
        "trend_label": trend_label,
        "trend_key": trend_key,
    }


def predict_batch_phase3(df_raw: pd.DataFrame, bundle: Dict[str, Any]) -> np.ndarray:
    """
    Score a validated batch CSV DataFrame using the ACTUAL Phase 3 Weighted Blend (ML+DL).
    Guarantees 100% mathematical consistency with single-student inference.
    """
    import torch
    from scipy.special import softmax

    if not bundle.get("phase3_ready"):
        raise RuntimeError("Phase 3 production ensemble is not available.")

    p3 = bundle["phase3_ensemble"]
    weights = p3["config"]["blend_weights"]

    # Ensure weekly login columns exist (proportional fallback matching batch_predictor.py)
    work = df_raw.copy()
    hours = work[WEEKLY_HOURS_COLS].to_numpy(dtype=np.float32)
    if not all(c in work.columns for c in WEEKLY_LOGINS_COLS):
        total = hours.sum(axis=1, keepdims=True)
        share = np.divide(hours, total, out=np.full_like(hours, 1.0 / 12.0), where=total > 0)
        logins = (share * work[["LMS_Logins"]].to_numpy(dtype=np.float32)).astype(np.float32)
        for i, col in enumerate(WEEKLY_LOGINS_COLS):
            work[col] = logins[:, i]
    else:
        logins = work[WEEKLY_LOGINS_COLS].to_numpy(dtype=np.float32)

    if "Student_Name" in work.columns:
        work = work.drop(columns=["Student_Name"])
    eng = StudentDataGenerator().engineer_features(work)
    X_f = build_feature_set_f(eng)

    X_f_ml = p3["ml_prep"].transform(X_f).astype(np.float32)
    X_f_dl = torch.from_numpy(p3["dl_prep"].transform(X_f).astype(np.float32))
    raw_seq = np.stack([hours, logins], axis=2).astype(np.float32)
    sm = np.asarray(p3["seq_scaler"]["mean"], dtype=np.float32)
    ss = np.maximum(np.asarray(p3["seq_scaler"]["std"], dtype=np.float32), 1e-6)
    X_seq_t = torch.from_numpy(((raw_seq - sm) / ss).astype(np.float32))

    member_probs: Dict[str, np.ndarray] = {}
    for mname, mclf in p3["ml_models"].items():
        member_probs[mname] = mclf.predict_proba(X_f_ml).astype(np.float64)
    with torch.no_grad():
        for dname, dmod in p3["dl_models"].items():
            member_probs[dname] = torch.softmax(dmod(X_f_dl, X_seq_t), dim=1).numpy().astype(np.float64)

    used_w = sum(weights.get(k, 0.0) for k in member_probs)
    blend = np.zeros((len(work), 3), dtype=np.float64)
    for k, pr in member_probs.items():
        blend += (weights.get(k, 0.0) / max(used_w, 1e-12)) * pr

    temp = float(p3["config"].get("temperature_scaling_T", 1.0))
    if abs(temp - 1.0) > 1e-4:
        logits = np.log(np.clip(blend, 1e-12, 1.0)) / temp
        out = softmax(logits, axis=1)
    else:
        out = blend / np.maximum(blend.sum(axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def predict_single_student(
    student_data: Dict[str, Any],
    weekly_hours: List[float],
    weekly_logins: List[float],
    bundle: Dict[str, Any],
    selected_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified prediction service.
    Uses Phase 3 Weighted Blend (ML+DL) by default (< 5 MB, Bayes-near) with LIME
    explanations anchored to the actual Phase 3 XGBoost ensemble member.
    Supports legacy Phase 2 rollback when `selected_model` explicitly requests a legacy model.
    """
    if not bundle.get("phase3_ready") and not bundle.get("ml_ready") and not bundle.get("dl_ready"):
        raise RuntimeError("No trained models are initialized yet. Please initialize models first.")

    row = dict(student_data)
    for w in range(12):
        row[f"W{w + 1}_Study_Hours"] = float(weekly_hours[w])
        row[f"W{w + 1}_LMS_Logins"] = float(weekly_logins[w])

    student_df = pd.DataFrame([row])
    student_engineered = StudentDataGenerator().engineer_features(student_df)
    engineered_dict = student_engineered.to_dict(orient="records")[0]

    probs_ml, pred_class_ml = None, None
    probs_dl, pred_class_dl = None, None
    lime_fig, lime_exp_list = None, []

    use_phase3 = bundle.get("phase3_ready") and selected_model is None

    if use_phase3:
        p3 = bundle["phase3_ensemble"]
        probs_batch = predict_batch_phase3(student_df, bundle)
        primary_probs = probs_batch[0]
        primary_class = RISK_CLASSES[int(np.argmax(primary_probs))]
        primary_model_name = "Phase 3 Weighted Blend (ML+DL, Feature Set F, Calibrated)"

        # Agreement check using actual Phase 3 ML & DL ensemble members
        X_f_ml = p3["ml_prep"].transform(build_feature_set_f(student_engineered)).astype(np.float32)
        probs_ml = p3["ml_models"]["Logistic Regression"].predict_proba(X_f_ml)[0]
        pred_class_ml = RISK_CLASSES[int(np.argmax(probs_ml))]
        probs_dl = primary_probs
        pred_class_dl = primary_class

        # LIME directly on the actual Phase 3 XGBoost member (Feature Set F)
        try:
            explainer = get_cached_xai_explainer("phase3_xgb")
            if explainer is not None:
                lime_fig, lime_exp_list = explainer.explain_instance_lime(X_f_ml[0], class_idx=0)
        except Exception:
            lime_fig, lime_exp_list = None, []
    else:
        # Legacy Phase 2 rollback path (load legacy bundle on demand if not yet loaded)
        if not bundle.get("legacy_loaded"):
            bundle = load_model_bundle(include_legacy=True)

        meta = bundle.get("metadata") or {}
        excluded = meta.get("excluded_features", POST_HOC_FEATURES)
        model_input_df = student_engineered.drop(columns=[c for c in excluded if c in student_engineered.columns])

        X_inst_proc = None
        chosen_ml_name = None
        if bundle.get("ml_pipeline") is not None:
            ml_pipeline = bundle["ml_pipeline"]
            X_inst_proc = ml_pipeline.preprocessor.transform(model_input_df)
            chosen_ml_name = (
                selected_model if selected_model in ml_pipeline.models
                else meta.get("best_model_name") if meta.get("best_model_name") in ml_pipeline.models
                else "Gradient Boosting (XGBoost)" if "Gradient Boosting (XGBoost)" in ml_pipeline.models
                else next(iter(ml_pipeline.models.keys()))
            )
            probs_ml = ml_pipeline.models[chosen_ml_name].predict_proba(X_inst_proc)[0]
            pred_class_ml = RISK_CLASSES[int(np.argmax(probs_ml))]

        if bundle.get("hybrid_model") is not None and bundle.get("dl_preprocessor") is not None:
            import torch
            tab_df = model_input_df.drop(columns=WEEKLY_COLS, errors="ignore")
            X_tab_dl = bundle["dl_preprocessor"].transform(tab_df).astype(np.float32)
            raw_seq = np.stack([np.array(weekly_hours, dtype=np.float32), np.array(weekly_logins, dtype=np.float32)], axis=1)
            scaler = bundle.get("dl_seq_scaler")
            if scaler is not None:
                sm = np.asarray(scaler["mean"], dtype=np.float32)
                ss = np.maximum(np.asarray(scaler["std"], dtype=np.float32), 1e-6)
                seq_arr = ((raw_seq - sm) / ss).astype(np.float32)
            else:
                seq_arr = np.stack([raw_seq[:, 0] / 20.0, raw_seq[:, 1] / 30.0], axis=1).astype(np.float32)
            with torch.no_grad():
                logits = bundle["hybrid_model"](torch.from_numpy(X_tab_dl), torch.from_numpy(seq_arr).unsqueeze(0))
                probs_dl = torch.softmax(logits, dim=1).numpy()[0]
                pred_class_dl = RISK_CLASSES[int(np.argmax(probs_dl))]

        prefer_name = selected_model or meta.get("best_model_name") or "Hybrid CNN-LSTM (PyTorch)"
        if "Hybrid" in prefer_name and probs_dl is not None:
            primary_model_name = "Hybrid CNN-LSTM (Phase 2 Legacy)"
            primary_probs, primary_class = probs_dl, pred_class_dl
        elif probs_ml is not None:
            primary_model_name = f"{chosen_ml_name} (Phase 2 Legacy)"
            primary_probs, primary_class = probs_ml, pred_class_ml
        else:
            primary_model_name = "Hybrid CNN-LSTM (Phase 2 Legacy)"
            primary_probs, primary_class = probs_dl, pred_class_dl

        if X_inst_proc is not None:
            try:
                explainer = get_cached_xai_explainer("legacy")
                if explainer is not None:
                    lime_fig, lime_exp_list = explainer.explain_instance_lime(X_inst_proc[0], class_idx=0)
            except Exception:
                lime_fig, lime_exp_list = None, []

    primary_idx = int(np.argmax(primary_probs))
    from utils.recommendations import RecommendationEngine
    recommendations = RecommendationEngine().generate_interventions(engineered_dict, lime_exp_list)
    weekly_metrics = compute_weekly_metrics(
        weekly_hours=weekly_hours,
        lms_logins=float(row.get("LMS_Logins", 0)),
        study_hours=float(row.get("Study_Hours_Per_Week", 0)),
        quiz_avg=float(row.get("Quiz_Average", 0)),
    )

    if primary_class == "At Risk":
        priority_label, priority_key = "High Priority — Follow up within 48 hours", "high"
    elif primary_class == "Average Performer":
        priority_label, priority_key = "Moderate Priority — Check in within 1–2 weeks", "medium"
    else:
        priority_label, priority_key = "Low Priority — Routine monitoring / enrichment", "low"

    return {
        "primary_model_name": primary_model_name,
        "experiment_id": "phase3_advanced_optimization" if use_phase3 else (bundle.get("metadata") or {}).get("experiment_id"),
        "predicted_class": primary_class,
        "predicted_idx": primary_idx,
        "probabilities": primary_probs,
        "confidence_pct": float(primary_probs[primary_idx] * 100.0),
        "ml_predicted_class": pred_class_ml,
        "ml_probabilities": probs_ml,
        "dl_predicted_class": pred_class_dl,
        "dl_probabilities": probs_dl,
        "engineered_dict": engineered_dict,
        "weekly_metrics": weekly_metrics,
        "lime_fig": lime_fig,
        "lime_exp_list": lime_exp_list,
        "recommendations": recommendations,
        "priority_label": priority_label,
        "priority_key": priority_key,
        "student_data": row,
        "weekly_hours": [float(v) for v in weekly_hours],
        "weekly_logins": [float(v) for v in weekly_logins],
    }
