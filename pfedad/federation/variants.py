"""Baseline FL variant clients: SCAFFOLD, Ditto, Local (no federation).

These share the same FedClient interface: set_data → local_train → server aggregates.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, List

from ..models.tranad import build_model


class ScaffoldClient:
    """SCAFFOLD (Karimireddy 2021): gradient correction via control variates.

    Correction: g_corrected = g_i - c_i + c_global
    Transmission: full body gradients (no Top-k compression, for fair comparison).
    """

    def __init__(self, client_id, n_sensors, model_cfg, train_cfg, device):
        self.client_id = client_id
        self.device = device
        self.model = build_model(n_sensors, model_cfg).to(device)
        self.train_cfg = train_cfg

        # Control variates (initialized to zero)
        self.c_i = {n: torch.zeros_like(p.data)
                    for n, p in self.model.body.named_parameters()}
        self.c_global = {n: torch.zeros_like(p.data)
                         for n, p in self.model.body.named_parameters()}

        self.total_bits_sent: int = 0

    def set_data(self, x_train):
        dataset = TensorDataset(x_train)
        bs = self.train_cfg["batch_size"]
        self.loader = DataLoader(
            dataset, batch_size=min(bs, len(x_train)),
            shuffle=True, drop_last=False
        )

    def receive_body(self, body_state_dict):
        body_sd = {k[len("body."):]: v for k, v in body_state_dict.items()
                   if k.startswith("body.")}
        self.model.body.load_state_dict(body_sd)

    def receive_global_control(self, c_global: dict):
        self.c_global = {k: v.clone().to(self.device) for k, v in c_global.items()}

    def local_train(self):
        self.model.train()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.train_cfg["lr"],
            weight_decay=self.train_cfg["weight_decay"],
        )

        body_before = {n: p.data.clone() for n, p in self.model.body.named_parameters()}

        for _ in range(self.train_cfg["local_epochs"]):
            for (xb,) in self.loader:
                xb = xb.to(self.device)
                optimizer.zero_grad()
                loss = self.model.reconstruction_loss(xb)
                loss.backward()

                # Apply SCAFFOLD gradient correction
                for n, p in self.model.body.named_parameters():
                    if p.grad is not None:
                        p.grad.data.add_(
                            self.c_global[n].to(self.device) - self.c_i[n]
                        )
                optimizer.step()

        # Compute pseudo-gradient and update local control variate
        raw_grads = {}
        for n, p in self.model.body.named_parameters():
            raw_grads[n] = body_before[n] - p.data

        # SCAFFOLD control variate update:
        # c_i_new = c_i - c_global + (1/E*lr) * (x_before - x_after)
        K = self.train_cfg["local_epochs"] * max(1, len(self.loader))
        lr = self.train_cfg["lr"]
        for n in self.c_i:
            self.c_i[n] = (self.c_i[n]
                           - self.c_global[n].to(self.device)
                           + raw_grads[n] / (K * lr))

        # Full body gradient (no compression)
        d_body = sum(p.numel() for p in self.model.body.parameters())
        self.total_bits_sent += d_body * 32

        return raw_grads, 0.5  # alpha=0.5 placeholder (not used for SCAFFOLD)

    def evaluate(self, x_test):
        self.model.eval()
        all_scores = []
        bs = self.train_cfg["batch_size"]
        for i in range(0, len(x_test), bs):
            xb = x_test[i: i + bs].to(self.device)
            s = self.model.anomaly_score(xb)
            all_scores.append(s)
        return torch.cat(all_scores, dim=0)


class DittoClient:
    """Ditto (Li 2021): proximal regularization for personalized FL.

    Loss = L_task(θ_i) + (λ/2) * ||θ_i - θ_global||²
    Transmits: full body gradients (no compression, standard Ditto).
    Local head is still local (consistent with our body/head split framework).
    """

    def __init__(self, client_id, n_sensors, model_cfg, train_cfg, device, lam=0.01):
        self.client_id = client_id
        self.device = device
        self.model = build_model(n_sensors, model_cfg).to(device)
        self.train_cfg = train_cfg
        self.lam = lam

        # Global body reference (for proximal term)
        self.global_body_params: Optional[dict] = None
        self.total_bits_sent: int = 0

    def set_data(self, x_train):
        dataset = TensorDataset(x_train)
        bs = self.train_cfg["batch_size"]
        self.loader = DataLoader(
            dataset, batch_size=min(bs, len(x_train)),
            shuffle=True, drop_last=False
        )

    def receive_body(self, body_state_dict):
        body_sd = {k[len("body."):]: v for k, v in body_state_dict.items()
                   if k.startswith("body.")}
        self.model.body.load_state_dict(body_sd)
        # Cache global params for proximal term
        self.global_body_params = {k: v.clone().to(self.device) for k, v in body_sd.items()}

    def local_train(self):
        self.model.train()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.train_cfg["lr"],
            weight_decay=self.train_cfg["weight_decay"],
        )

        body_before = {n: p.data.clone() for n, p in self.model.body.named_parameters()}

        for _ in range(self.train_cfg["local_epochs"]):
            for (xb,) in self.loader:
                xb = xb.to(self.device)
                optimizer.zero_grad()
                loss = self.model.reconstruction_loss(xb)

                # Proximal term: (λ/2) * ||body_params - global_body_params||²
                if self.global_body_params is not None:
                    prox = sum(
                        ((p - self.global_body_params[n].to(self.device)) ** 2).sum()
                        for n, p in self.model.body.named_parameters()
                    )
                    loss = loss + (self.lam / 2.0) * prox

                loss.backward()
                optimizer.step()

        raw_grads = {n: body_before[n] - p.data
                     for n, p in self.model.body.named_parameters()}

        d_body = sum(p.numel() for p in self.model.body.parameters())
        self.total_bits_sent += d_body * 32

        return raw_grads, 0.5

    def evaluate(self, x_test):
        self.model.eval()
        all_scores = []
        bs = self.train_cfg["batch_size"]
        for i in range(0, len(x_test), bs):
            xb = x_test[i: i + bs].to(self.device)
            s = self.model.anomaly_score(xb)
            all_scores.append(s)
        return torch.cat(all_scores, dim=0)


class LocalClient:
    """Local-only training: no federation, no communication (lower bound)."""

    def __init__(self, client_id, n_sensors, model_cfg, train_cfg, device):
        self.client_id = client_id
        self.device = device
        self.model = build_model(n_sensors, model_cfg).to(device)
        self.train_cfg = train_cfg
        self.total_bits_sent: int = 0

    def set_data(self, x_train):
        dataset = TensorDataset(x_train)
        bs = self.train_cfg["batch_size"]
        self.loader = DataLoader(
            dataset, batch_size=min(bs, len(x_train)),
            shuffle=True, drop_last=False
        )

    def receive_body(self, body_state_dict):
        pass  # local client ignores server broadcasts

    def local_train(self):
        self.model.train()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.train_cfg["lr"],
            weight_decay=self.train_cfg["weight_decay"],
        )
        for _ in range(self.train_cfg["local_epochs"]):
            for (xb,) in self.loader:
                xb = xb.to(self.device)
                optimizer.zero_grad()
                self.model.reconstruction_loss(xb).backward()
                optimizer.step()
        # No gradients to return (nothing transmitted)
        return {}, 0.5

    def evaluate(self, x_test):
        self.model.eval()
        all_scores = []
        bs = self.train_cfg["batch_size"]
        for i in range(0, len(x_test), bs):
            xb = x_test[i: i + bs].to(self.device)
            s = self.model.anomaly_score(xb)
            all_scores.append(s)
        return torch.cat(all_scores, dim=0)
