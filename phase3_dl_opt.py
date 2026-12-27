"""
Phase 3 Advanced PyTorch Deep Learning Optimization (5 Architectures).

Architectures:
1. Hybrid CNN-LSTM v2 (LayerNorm, residual fusion, wider sequence branch)
2. Residual Gated MLP (Feature Set F tabular baseline)
3. Bidirectional LSTM + Temporal Attention
4. GRU + Feature Gating
5. Tabular + Temporal Transformer Encoder

Strictly fits tabular preprocessor and per-channel sequence scaler on dl_train (35k) ONLY.
Never touches Phase 2 test or fresh independent test cohort for early stopping or selection!
"""

import json
import os
import pickle
import random
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.split_utils import LABEL_MAPPING, create_shared_split
from data.student_data_generator import WEEKLY_HOURS_COLS, WEEKLY_LOGINS_COLS
from phase3_features import CAT_COLS, build_feature_set_f

OUT_DIR = "experiments/phase3_advanced_optimization/dl_trials"
CKPT_DIR = "experiments/phase3_advanced_optimization/checkpoints/dl"
SEED = 42


def seed_all(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabSeqDataset(Dataset):
    def __init__(self, X_tab: np.ndarray, X_seq: np.ndarray, y: np.ndarray):
        self.X_tab = torch.from_numpy(X_tab.astype(np.float32))
        self.X_seq = torch.from_numpy(X_seq.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_tab[idx], self.X_seq[idx], self.y[idx]


# --- 1. Hybrid CNN-LSTM v2 ---
class HybridCNNLSTMv2(nn.Module):
    def __init__(self, tab_dim: int, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(64, 64, num_layers=1, batch_first=True)
        self.tab = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x_tab, x_seq):
        s = self.conv(x_seq.permute(0, 2, 1)).permute(0, 2, 1)
        _, (hn, _) = self.lstm(s)
        t = self.tab(x_tab)
        return self.head(torch.cat([t, hn.squeeze(0)], dim=1))


# --- 2. Residual Gated MLP ---
class ResGatedBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = u * torch.sigmoid(v)
        h = self.drop(h)
        return x + self.fc2(h)


class ResidualGatedMLP(nn.Module):
    def __init__(self, tab_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(tab_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.b1 = ResGatedBlock(hidden, dropout)
        self.b2 = ResGatedBlock(hidden, dropout)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 3))

    def forward(self, x_tab, x_seq=None):
        h = self.inp(x_tab)
        h = self.b2(self.b1(h))
        return self.out(h)


# --- 3. BiLSTM + Temporal Attention ---
class BiLSTMAttentionNet(nn.Module):
    def __init__(self, tab_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.attn = nn.Linear(hidden * 2, 1)
        self.tab = nn.Sequential(
            nn.Linear(tab_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(96 + hidden * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x_tab, x_seq):
        out, _ = self.lstm(x_seq)  # (B, 12, 2H)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (out * w).sum(dim=1)
        return self.head(torch.cat([self.tab(x_tab), ctx], dim=1))


# --- 4. GRU + Feature Gating ---
class GatedGRUNet(nn.Module):
    def __init__(self, tab_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(2, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.tab = nn.Sequential(nn.Linear(tab_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.Linear(64 + hidden, 64 + hidden), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(64 + hidden, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x_tab, x_seq):
        _, hn = self.gru(x_seq)
        s = hn[-1]
        t = self.tab(x_tab)
        z = torch.cat([t, s], dim=1)
        z = z * self.gate(z)
        return self.head(z)


# --- 5. Transformer Encoder (Tabular + 12 Weekly Tokens) ---
class TabSeqTransformer(nn.Module):
    def __init__(self, tab_dim: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.seq_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 13, d_model) * 0.02)
        self.cls_tab = nn.Sequential(nn.Linear(tab_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.tab_skip = nn.Sequential(nn.Linear(tab_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(d_model + 64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x_tab, x_seq):
        seq_tok = self.seq_proj(x_seq)
        cls_tok = self.cls_tab(x_tab).unsqueeze(1)
        tokens = torch.cat([cls_tok, seq_tok], dim=1) + self.pos_emb
        enc = self.encoder(tokens)
        pooled = enc[:, 0]
        return self.head(torch.cat([pooled, self.tab_skip(x_tab)], dim=1))


def train_one_arch(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    p2_loader: DataLoader,
    ind_loader: DataLoader,
    epochs: int = 40,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-4,
    patience: int = 8,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    seed_all(SEED)
    model = model.to(device)
    safe = name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")
    ckpt_path = os.path.join(CKPT_DIR, safe, "best_model.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = []
    best_ll = float("inf")
    best_ep = 0
    bad = 0
    t_total = time.time()

    def _predict_loader(loader):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for xt, xs, y in loader:
                logits = model(xt.to(device), xs.to(device))
                ps.append(torch.softmax(logits, dim=1).cpu().numpy())
                ys.append(y.numpy())
        return np.concatenate(ys), np.concatenate(ps)

    for ep in range(1, epochs + 1):
        te = time.time()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for xt, xs, y in train_loader:
            xt, xs, y = xt.to(device), xs.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(xt, xs)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_n += len(y)
        scheduler.step()
        tr_loss /= tr_n

        yv, pv = _predict_loader(val_loader)
        v_ll = float(log_loss(yv, pv))
        v_pred = pv.argmax(axis=1)
        mp, mr, mf1, _ = precision_recall_fscore_support(yv, v_pred, average="macro", zero_division=0)
        v_acc = float(accuracy_score(yv, v_pred))
        lr_cur = float(optimizer.param_groups[0]["lr"])

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(v_ll, 5),
            "val_acc": round(v_acc, 5),
            "val_macro_precision": round(float(mp), 5),
            "val_macro_recall": round(float(mr), 5),
            "val_macro_f1": round(float(mf1), 5),
            "lr": lr_cur,
            "duration_s": round(time.time() - te, 2),
        })

        if v_ll < best_ll - 1e-5:
            best_ll = v_ll
            best_ep = ep
            bad = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                break

    train_time = time.time() - t_total
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    _, p_val = _predict_loader(val_loader)
    _, p_p2 = _predict_loader(p2_loader)
    t_inf = time.time()
    _, p_ind = _predict_loader(ind_loader)
    inf_time = time.time() - t_inf

    best_row = next(r for r in history if r["epoch"] == best_ep)
    meta = {
        "checkpoint_path": ckpt_path,
        "best_epoch": best_ep,
        "epochs_trained": len(history),
        "best_val_loss": best_ll,
        "best_val_acc": best_row["val_acc"],
        "best_val_macro_f1": best_row["val_macro_f1"],
        "training_time_s": float(train_time),
        "ind_inference_time_s": float(inf_time),
        "lr": lr,
        "weight_decay": weight_decay,
        "history": history,
    }
    print(f"  [{name:28s}] BestEp={best_ep:2d}/{len(history):2d} | ValLL={best_ll:.4f} ValAcc={best_row['val_acc']:.4f} ValF1={best_row['val_macro_f1']:.4f} | t={train_time:.1f}s", flush=True)
    return meta, p_val.astype(np.float32), p_p2.astype(np.float32), p_ind.astype(np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 3 Advanced PyTorch DL Suite (device={device}) ===", flush=True)

    df = pd.read_csv("data/generated/student_performance_50000.csv")
    df_ind = pd.read_csv("experiments/phase3_advanced_optimization/final_evaluation/independent_test_20000.csv")
    splits = create_shared_split(df, test_size=0.2, val_size_of_train=0.125, random_state=SEED)
    dtr, dva, te = splits["dl_train_idx"], splits["dl_val_idx"], splits["test_idx"]

    # Feature Set F tabular + raw 12-week sequence (standardized ONLY on dl_train!)
    X_all = build_feature_set_f(df)
    y_all = df["Risk_Level"].map(LABEL_MAPPING).to_numpy()
    X_ind_tab_df = build_feature_set_f(df_ind)
    y_ind = df_ind["Risk_Level"].map(LABEL_MAPPING).to_numpy()

    num_cols = [c for c in X_all.columns if c not in CAT_COLS]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ], remainder="drop")
    Xt_tr = prep.fit_transform(X_all.iloc[dtr]).astype(np.float32)
    Xt_va = prep.transform(X_all.iloc[dva]).astype(np.float32)
    Xt_p2 = prep.transform(X_all.iloc[te]).astype(np.float32)
    Xt_in = prep.transform(X_ind_tab_df).astype(np.float32)

    def _raw_seq(d):
        return np.stack([d[WEEKLY_HOURS_COLS].to_numpy(np.float32), d[WEEKLY_LOGINS_COLS].to_numpy(np.float32)], axis=2)

    rs_tr = _raw_seq(df.iloc[dtr])
    s_mean = rs_tr.mean(axis=(0, 1)).astype(np.float32)
    s_std = np.maximum(rs_tr.std(axis=(0, 1)), 1e-6).astype(np.float32)

    Xs_tr = (rs_tr - s_mean) / s_std
    Xs_va = (_raw_seq(df.iloc[dva]) - s_mean) / s_std
    Xs_p2 = (_raw_seq(df.iloc[te]) - s_mean) / s_std
    Xs_in = (_raw_seq(df_ind) - s_mean) / s_std

    with open(os.path.join(OUT_DIR, "dl_f_preprocessor.pkl"), "wb") as f:
        pickle.dump(prep, f)
    with open(os.path.join(OUT_DIR, "dl_f_seq_scaler.pkl"), "wb") as f:
        pickle.dump({"mean": s_mean, "std": s_std}, f)

    bs = 256
    tr_loader = DataLoader(TabSeqDataset(Xt_tr, Xs_tr, y_all[dtr]), batch_size=bs, shuffle=True)
    va_loader = DataLoader(TabSeqDataset(Xt_va, Xs_va, y_all[dva]), batch_size=512, shuffle=False)
    p2_loader = DataLoader(TabSeqDataset(Xt_p2, Xs_p2, y_all[te]), batch_size=512, shuffle=False)
    in_loader = DataLoader(TabSeqDataset(Xt_in, Xs_in, y_ind), batch_size=512, shuffle=False)

    tab_dim = Xt_tr.shape[1]
    archs = [
        ("Hybrid CNN-LSTM v2", HybridCNNLSTMv2(tab_dim, dropout=0.22), 1.2e-3, 4e-4),
        ("Residual Gated MLP", ResidualGatedMLP(tab_dim, hidden=128, dropout=0.25), 1.2e-3, 5e-4),
        ("BiLSTM + Attention", BiLSTMAttentionNet(tab_dim, hidden=48, dropout=0.22), 1.5e-3, 4e-4),
        ("Gated GRU Net", GatedGRUNet(tab_dim, hidden=48, dropout=0.22), 1.5e-3, 4e-4),
        ("TabSeq Transformer", TabSeqTransformer(tab_dim, d_model=48, nhead=4, num_layers=2, dropout=0.2), 1.2e-3, 4e-4),
    ]

    dl_summary, val_probs, p2_probs, ind_probs = {}, {}, {}, {}
    for name, mod, lr, wd in archs:
        meta, pv, pp2, pin = train_one_arch(
            name, mod, tr_loader, va_loader, p2_loader, in_loader,
            epochs=35, lr=lr, weight_decay=wd, patience=7, device=device,
        )
        dl_summary[name] = meta
        val_probs[name] = pv
        p2_probs[name] = pp2
        ind_probs[name] = pin

    np.savez_compressed(os.path.join(OUT_DIR, "dl_val_probs.npz"), **val_probs)
    np.savez_compressed(os.path.join(OUT_DIR, "dl_p2_test_probs.npz"), **p2_probs)
    np.savez_compressed(os.path.join(OUT_DIR, "dl_ind_test_probs.npz"), **ind_probs)
    with open(os.path.join(OUT_DIR, "dl_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"tab_dim": int(tab_dim), "batch_size": bs, "device": str(device), "seq_scaler": {"mean": s_mean.tolist(), "std": s_std.tolist()}, "models": dl_summary}, f, indent=2)
    print("=== PHASE 3 DL SUITE COMPLETE ===")


if __name__ == "__main__":
    main()
