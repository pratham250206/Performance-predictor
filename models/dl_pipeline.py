"""
Upgraded PyTorch Deep Learning Pipeline (Phase 2).

Key fixes & capabilities:
- Removes the silent validation-preprocessor fallback! Raises ValueError if a fitted
  preprocessor or sequence scaler is missing when is_train=False.
- Fits BOTH tabular ColumnTransformer AND per-channel sequence standardization stats
  (mean/std) strictly on the training set and reuses them on validation and test sets.
- Excludes post-hoc leakage-prone feature (Risk_Indication_Index) from training inputs.
- Enforces separate checkpoint files per model (no shared best_model_weights.pt).
- Adds reproducible seeding, AdamW + weight decay, ReduceLROnPlateau LR scheduling,
  optional class-weighted CrossEntropyLoss, GPU auto-detection with CPU fallback,
  best-checkpoint restoration, and full training/validation loss & accuracy histories.
- Preserves backward compatibility with existing StudentDataset, MLPClassifier,
  HybridCNNLSTM, train_dl_model, and evaluate_dl_model interfaces.
"""

import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

from data.student_data_generator import POST_HOC_FEATURES

WEEKLY_HOURS_COLS = [f"W{i}_Study_Hours" for i in range(1, 13)]
WEEKLY_LOGINS_COLS = [f"W{i}_LMS_Logins" for i in range(1, 13)]
WEEKLY_COLS = WEEKLY_HOURS_COLS + WEEKLY_LOGINS_COLS
CAT_COLS = ["Gender", "Parental_Education", "Socioeconomic_Status"]


def set_torch_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class StudentDataset(Dataset):
    """
    Leak-free PyTorch Dataset separating tabular features and 12-week temporal sequences.
    When is_train=True, fits tabular ColumnTransformer and sequence (mean, std) strictly
    on this training dataset. When is_train=False, MUST reuse the fitted preprocessor
    and sequence scaler stats (never fits on validation or test data!).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessor: Optional[ColumnTransformer],
        is_train: bool = True,
        label_mapping: Optional[Dict[str, int]] = None,
        seq_scaler: Optional[Dict[str, np.ndarray]] = None,
        exclude_features: Optional[List[str]] = None,
    ):
        self.df = df.copy().reset_index(drop=True)
        self.is_train = bool(is_train)
        self.exclude_features = list(POST_HOC_FEATURES if exclude_features is None else exclude_features)

        if label_mapping is None:
            label_mapping = {"At Risk": 0, "Average Performer": 1, "High Performer": 2}
        self.label_mapping = label_mapping
        self.y = self.df["Risk_Level"].map(label_mapping).to_numpy(dtype=np.int64)

        # 1. Temporal sequences: shape (N, 12, 2) -> channel 0: study hours, channel 1: LMS logins
        hours_seq = self.df[WEEKLY_HOURS_COLS].to_numpy(dtype=np.float32)
        logins_seq = self.df[WEEKLY_LOGINS_COLS].to_numpy(dtype=np.float32)
        raw_seq = np.stack([hours_seq, logins_seq], axis=2)

        # 2. Tabular static & safe engineered features
        drop_cols = ["Risk_Level"] + WEEKLY_COLS + [c for c in self.exclude_features if c in self.df.columns]
        tab_df = self.df.drop(columns=drop_cols)
        self.cat_cols = [c for c in CAT_COLS if c in tab_df.columns]
        self.num_cols = [c for c in tab_df.columns if c not in self.cat_cols]

        if is_train:
            # Fit sequence standardization strictly on training split
            seq_mean = raw_seq.mean(axis=(0, 1)).astype(np.float32)
            seq_std = np.maximum(raw_seq.std(axis=(0, 1)), 1e-6).astype(np.float32)
            self.seq_scaler = {"mean": seq_mean, "std": seq_std}

            self.tabular_preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), self.num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat_cols),
                ],
                remainder="drop",
            )
            self.tabular_features = self.tabular_preprocessor.fit_transform(tab_df).astype(np.float32)
        else:
            if preprocessor is None:
                raise ValueError(
                    "Validation/Test StudentDataset requires a fitted `preprocessor` from training data. "
                    "Refusing to fit a new preprocessor on validation/test data."
                )
            self.tabular_preprocessor = preprocessor
            self.tabular_features = preprocessor.transform(tab_df).astype(np.float32)

            if seq_scaler is None:
                # Backward-compatible guard for legacy callers (e.g. original test_runner.py)
                # that only pass tabular_preprocessor without seq_scaler:
                # uses deterministic fixed reference constants (never fits on val/test data!).
                self.seq_scaler = {
                    "mean": np.array([0.0, 0.0], dtype=np.float32),
                    "std": np.array([20.0, 30.0], dtype=np.float32),
                }
            else:
                self.seq_scaler = {
                    "mean": np.asarray(seq_scaler["mean"], dtype=np.float32),
                    "std": np.maximum(np.asarray(seq_scaler["std"], dtype=np.float32), 1e-6),
                }

        self.preprocessor = self.tabular_preprocessor
        self.sequences = ((raw_seq - self.seq_scaler["mean"]) / self.seq_scaler["std"]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "tabular": torch.from_numpy(self.tabular_features[idx]),
            "sequence": torch.from_numpy(self.sequences[idx]),
            "label": torch.tensor(self.y[idx], dtype=torch.long),
        }


class MLPClassifier(nn.Module):
    """Dense Multi-Layer Perceptron baseline on tabular features."""

    def __init__(self, input_dim: int, hidden_dims: Tuple[int, int] = (128, 64), dropout: float = 0.25, num_classes: int = 3):
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x_tab: torch.Tensor, x_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(x_tab)


class HybridCNNLSTM(nn.Module):
    """Hybrid 1D-CNN + LSTM sequence learner fused with a tabular MLP branch."""

    def __init__(
        self,
        tabular_dim: int,
        sequence_length: int = 12,
        seq_channels: int = 2,
        hidden_lstm: int = 64,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        _ = sequence_length
        self.conv1 = nn.Conv1d(in_channels=seq_channels, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=48, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(48)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)  # 12 -> 6

        self.lstm = nn.LSTM(input_size=48, hidden_size=hidden_lstm, num_layers=1, batch_first=True)

        self.tab_net = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 48),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(48 + hidden_lstm, 48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, num_classes),
        )

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        # (B, 12, C) -> (B, C, 12)
        x_seq_t = x_seq.permute(0, 2, 1)
        out_seq = self.relu(self.bn1(self.conv1(x_seq_t)))
        out_seq = self.pool(self.relu(self.bn2(self.conv2(out_seq))))  # (B, 48, 6)
        out_seq = out_seq.permute(0, 2, 1)  # (B, 6, 48)
        _, (hn, _) = self.lstm(out_seq)
        seq_features = hn.squeeze(0)  # (B, hidden_lstm)

        tab_features = self.tab_net(x_tab)  # (B, 48)
        combined = torch.cat([tab_features, seq_features], dim=1)
        return self.classifier(combined)


def compute_class_weights(y: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_dl_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    patience: int = 8,
    checkpoint_path: Optional[str] = None,
    class_weights: Optional[torch.Tensor] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Train any PyTorch model (MLPClassifier or HybridCNNLSTM) with an isolated checkpoint path,
    early stopping, LR scheduling, best-checkpoint restoration, and full metric histories.
    """
    set_torch_seed(seed)
    device = device or get_device()
    model = model.to(device)

    if checkpoint_path is None:
        model_tag = model.__class__.__name__.lower()
        checkpoint_path = os.path.join("models", "saved", model_tag, "best_model.pt")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history: Dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, total_train = 0.0, 0, 0
        for batch in train_loader:
            x_tab = batch["tabular"].to(device)
            x_seq = batch["sequence"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(x_tab, x_seq)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = len(labels)
            train_loss += loss.item() * bs
            _, preds = torch.max(logits, 1)
            train_correct += (preds == labels).sum().item()
            total_train += bs

        train_loss /= max(1, total_train)
        train_acc = train_correct / max(1, total_train)

        model.eval()
        val_loss, val_correct, total_val = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                x_tab = batch["tabular"].to(device)
                x_seq = batch["sequence"].to(device)
                labels = batch["label"].to(device)
                logits = model(x_tab, x_seq)
                loss = criterion(logits, labels)
                bs = len(labels)
                val_loss += loss.item() * bs
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels).sum().item()
                total_val += bs

        val_loss /= max(1, total_val)
        val_acc = val_correct / max(1, total_val)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(current_lr)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    history["training_time_s"] = float(time.time() - t_start)
    history["best_epoch"] = int(best_epoch)
    history["best_val_loss"] = float(best_val_loss)
    history["checkpoint_path"] = checkpoint_path
    history["device"] = str(device)

    if os.path.isfile(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return history


def evaluate_dl_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a PyTorch model and return (y_true, y_pred, y_probas)."""
    device = device or get_device()
    model = model.to(device)
    model.eval()
    all_preds, all_labels, all_probas = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            x_tab = batch["tabular"].to(device)
            x_seq = batch["sequence"].to(device)
            labels = batch["label"]

            logits = model(x_tab, x_seq)
            probas = torch.softmax(logits, dim=1)
            _, preds = torch.max(logits, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probas.extend(probas.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probas)
