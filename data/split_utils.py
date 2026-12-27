"""Shared deterministic stratified train/validation/test splitting utility for ML and DL experiments."""

import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAPPING = {"At Risk": 0, "Average Performer": 1, "High Performer": 2}
INVERSE_LABEL_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}


def create_shared_split(
    df: pd.DataFrame,
    target_col: str = "Risk_Level",
    test_size: float = 0.2,
    val_size_of_train: float = 0.125,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Create reproducible, stratified split indices shared across ALL ML and DL experiments.
    - test_idx: 20% untouched final test partition.
    - train_full_idx: 80% training partition (used for 5-fold stratified CV in ML tuning).
    - dl_train_idx / dl_val_idx: stratified 70% / 10% split carved strictly from train_full_idx
      for Deep Learning early stopping and LR scheduling (test_idx remains untouched!).
    """
    y = df[target_col].map(LABEL_MAPPING).to_numpy()
    all_idx = np.arange(len(df))

    train_full_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    dl_train_idx, dl_val_idx = train_test_split(
        train_full_idx,
        test_size=val_size_of_train,
        random_state=random_state,
        stratify=y[train_full_idx],
    )

    # Verify zero overlap across partitions
    assert len(set(train_full_idx) & set(test_idx)) == 0, "Train/test leakage detected!"
    assert len(set(dl_train_idx) & set(dl_val_idx)) == 0, "DL train/val leakage detected!"
    assert len(set(dl_train_idx) & set(test_idx)) == 0, "DL train/test leakage detected!"
    assert len(set(dl_val_idx) & set(test_idx)) == 0, "DL val/test leakage detected!"

    return {
        "train_full_idx": np.sort(train_full_idx),
        "test_idx": np.sort(test_idx),
        "dl_train_idx": np.sort(dl_train_idx),
        "dl_val_idx": np.sort(dl_val_idx),
        "random_state": int(random_state),
    }


def save_split_metadata(splits: Dict[str, np.ndarray], df: pd.DataFrame, folder: str, target_col: str = "Risk_Level") -> str:
    """Persist split indices (.npz) and human-readable distribution summary (.json)."""
    os.makedirs(folder, exist_ok=True)
    npz_path = os.path.join(folder, "split_indices.npz")
    np.savez_compressed(
        npz_path,
        train_full_idx=splits["train_full_idx"],
        test_idx=splits["test_idx"],
        dl_train_idx=splits["dl_train_idx"],
        dl_val_idx=splits["dl_val_idx"],
    )

    def _dist(idxs: np.ndarray) -> Dict[str, int]:
        return df.iloc[idxs][target_col].value_counts().to_dict()

    # Duplicate check across train/test boundaries
    feature_cols = [c for c in df.columns if c != target_col]
    train_hashes = set(pd.util.hash_pandas_object(df.iloc[splits["train_full_idx"]][feature_cols], index=False))
    test_hashes = set(pd.util.hash_pandas_object(df.iloc[splits["test_idx"]][feature_cols], index=False))
    exact_overlap = len(train_hashes & test_hashes)

    meta = {
        "random_state": splits["random_state"],
        "total_rows": int(len(df)),
        "train_full_size": int(len(splits["train_full_idx"])),
        "test_size": int(len(splits["test_idx"])),
        "dl_train_size": int(len(splits["dl_train_idx"])),
        "dl_val_size": int(len(splits["dl_val_idx"])),
        "exact_feature_row_overlap_train_test": int(exact_overlap),
        "class_distribution": {
            "train_full": _dist(splits["train_full_idx"]),
            "test": _dist(splits["test_idx"]),
            "dl_train": _dist(splits["dl_train_idx"]),
            "dl_val": _dist(splits["dl_val_idx"]),
        },
    }
    json_path = os.path.join(folder, "split_metadata.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return json_path


def load_split_indices(folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(os.path.join(folder, "split_indices.npz"))
    return (
        data["train_full_idx"],
        data["test_idx"],
        data["dl_train_idx"],
        data["dl_val_idx"],
    )
