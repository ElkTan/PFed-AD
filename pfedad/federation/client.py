"""PFed-AD federated client.

Each client holds:
  - a local copy of the shared body (updated each round via server broadcast)
  - a local head (never transmitted, trained purely locally)
  - an error buffer for Top-k error feedback
  - the previous alpha value for optional EMA smoothing
"""

import copy
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, List

from ..models.tranad import PFedADModel, build_model
from ..compression.topk import (
    ErrorBuffer, compute_alignment_score, compute_k, compress_gradients
)


class FedClient:
    def __init__(
        self,
        client_id: int,
        n_sensors: int,
        model_cfg: dict,
        train_cfg: dict,
        compression_cfg: dict,
        device: torch.device,
    ):
        self.client_id = client_id
        self.device = device
        self.model = build_model(n_sensors, model_cfg).to(device)
        self.train_cfg = train_cfg
        self.comp_cfg = compression_cfg

        self.error_buffer = ErrorBuffer()
        self.prev_alpha: float = 0.5
        self.global_body_grads: Optional[List[torch.Tensor]] = None  # from last round

        # Comm stats
        self.total_bits_sent: int = 0

    def set_data(self, x_train: torch.Tensor):
        """Set local training data (window tensors already pre-processed)."""
        dataset = TensorDataset(x_train)
        bs = self.train_cfg["batch_size"]
        self.loader = DataLoader(
            dataset,
            batch_size=min(bs, len(x_train)),
            shuffle=True,
            drop_last=False,
        )

    def receive_body(self, body_state_dict: dict):
        """Update local body from server broadcast."""
        self.model.load_body_state_dict(body_state_dict)

    def local_train(self) -> dict:
        """
        Run E local epochs. Returns compressed body gradients for server aggregation.
        Head is updated in-place and never returned.
        """
        self.model.train()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.train_cfg["lr"],
            weight_decay=self.train_cfg["weight_decay"],
        )

        # snapshot body params before local training (to compute gradient delta)
        body_before = {
            n: p.data.clone()
            for n, p in self.model.body.named_parameters()
        }

        for _ in range(self.train_cfg["local_epochs"]):
            for (x_batch,) in self.loader:
                x_batch = x_batch.to(self.device)
                optimizer.zero_grad()
                loss = self.model.reconstruction_loss(x_batch)
                loss.backward()
                optimizer.step()

        # pseudo-gradient = param_before - param_after (sign matches aggregation convention)
        raw_grads = {}
        for n, p in self.model.body.named_parameters():
            raw_grads[n] = body_before[n] - p.data  # delta θ

        # Compute alignment score
        local_grad_list = [raw_grads[n] for n in raw_grads]
        alpha = compute_alignment_score(
            local_grads=local_grad_list,
            global_grads=self.global_body_grads,
            ema_beta=self.comp_cfg.get("ema_beta", 0.0),
            prev_alpha=self.prev_alpha,
        )
        self.prev_alpha = alpha

        # Compress
        sparse_grads, _, bits = compress_gradients(
            grads=raw_grads,
            alpha=alpha,
            k_min=self.comp_cfg["k_min"],
            k_max=self.comp_cfg["k_max"],
            error_buffer=self.error_buffer,
            use_error_feedback=self.comp_cfg.get("use_error_feedback", True),
        )
        self.total_bits_sent += bits

        return sparse_grads, alpha

    def evaluate(self, x_test: torch.Tensor) -> torch.Tensor:
        """Return per-timestep anomaly scores: shape (T,)."""
        self.model.eval()
        all_scores = []
        batch_size = self.train_cfg["batch_size"]
        for i in range(0, len(x_test), batch_size):
            x_batch = x_test[i: i + batch_size].to(self.device)
            score = self.model.anomaly_score(x_batch)  # (B, T_w)
            all_scores.append(score)
        scores = torch.cat(all_scores, dim=0)  # (N_windows, T_w)
        return scores
