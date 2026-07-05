"""TranAD backbone with body/head split for PFed-AD.

Body = Transformer encoder (globally shared, federated aggregated).
Head = Reconstruction decoder (local per-client, never transmitted).
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerBody(nn.Module):
    """Shared encoder body — globally aggregated in federation."""

    def __init__(self, n_sensors: int, d_model: int, n_heads: int,
                 n_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(n_sensors, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_sensors) → z: (B, T, d_model)
        z = self.input_proj(x)
        z = self.pos_enc(z)
        z = self.encoder(z)
        return z

    def body_parameters(self):
        return list(self.parameters())


class ReconstructionHead(nn.Module):
    """Local reconstruction decoder — never transmitted, trained locally."""

    def __init__(self, d_model: int, n_sensors: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_sensors),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, T, d_model) → x_hat: (B, T, n_sensors)
        return self.net(z)

    def head_parameters(self):
        return list(self.parameters())


class PFedADModel(nn.Module):
    """Full PFed-AD model: body (shared) + head (local)."""

    def __init__(self, n_sensors: int, d_model: int = 64, n_heads: int = 4,
                 n_encoder_layers: int = 2, d_ff: int = 256,
                 dropout: float = 0.1, head_hidden: int = 128):
        super().__init__()
        self.body = TransformerBody(n_sensors, d_model, n_heads,
                                    n_encoder_layers, d_ff, dropout)
        self.head = ReconstructionHead(d_model, n_sensors, head_hidden)
        self.n_sensors = n_sensors

    def forward(self, x: torch.Tensor):
        # x: (B, T, n_sensors)
        z = self.body(x)
        x_hat = self.head(z)
        return x_hat

    def reconstruction_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = self.forward(x)
        return nn.functional.mse_loss(x_hat, x)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Point-wise reconstruction error: (B, T) — used for detection."""
        with torch.no_grad():
            x_hat = self.forward(x)
            score = ((x - x_hat) ** 2).mean(dim=-1)  # (B, T)
        return score

    def body_parameters(self):
        return list(self.body.parameters())

    def head_parameters(self):
        return list(self.head.parameters())

    def get_body_state_dict(self):
        return {f"body.{k}": v for k, v in self.body.state_dict().items()}

    def load_body_state_dict(self, state_dict: dict):
        body_sd = {k[len("body."):]: v for k, v in state_dict.items()
                   if k.startswith("body.")}
        self.body.load_state_dict(body_sd)


def build_model(n_sensors: int, cfg: dict) -> PFedADModel:
    return PFedADModel(
        n_sensors=n_sensors,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
        head_hidden=cfg["head_hidden"],
    )
