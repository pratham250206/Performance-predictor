"""Production PyTorch neural network architectures used by the Phase 3 Weighted Blend (ML+DL)."""

import torch
import torch.nn as nn


class ResGatedBlock(nn.Module):
    """Residual GLU-style gated MLP block."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = u * torch.sigmoid(v)
        h = self.drop(h)
        return x + self.fc2(h)


class ResidualGatedMLP(nn.Module):
    """Gated residual tabular neural network."""

    def __init__(self, tab_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(tab_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.b1 = ResGatedBlock(hidden, dropout)
        self.b2 = ResGatedBlock(hidden, dropout)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 3))

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor = None) -> torch.Tensor:
        h = self.inp(x_tab)
        h = self.b2(self.b1(h))
        return self.out(h)


class BiLSTMAttentionNet(nn.Module):
    """Bidirectional LSTM with temporal attention pooling fused with tabular branch."""

    def __init__(self, tab_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            2, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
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

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (out * w).sum(dim=1)
        return self.head(torch.cat([self.tab(x_tab), ctx], dim=1))


class TabSeqTransformer(nn.Module):
    """Transformer Encoder over 12 weekly tokens + tabular CLS token."""

    def __init__(
        self,
        tab_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.seq_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 13, d_model) * 0.02)
        self.cls_tab = nn.Sequential(
            nn.Linear(tab_dim, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.tab_skip = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + 64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        seq_tok = self.seq_proj(x_seq)
        cls_tok = self.cls_tab(x_tab).unsqueeze(1)
        tokens = torch.cat([cls_tok, seq_tok], dim=1) + self.pos_emb
        enc = self.encoder(tokens)
        pooled = enc[:, 0]
        return self.head(torch.cat([pooled, self.tab_skip(x_tab)], dim=1))
