"""PFed-AD federated server.

Aggregates body gradients only. Head parameters stay local.
Broadcasts updated body state dict back to all clients.
"""

import copy
import torch
from typing import List, Dict, Optional


class FedServer:
    def __init__(self, initial_body_state_dict: dict, lr: float = 0.001):
        # Server maintains the canonical body parameters
        self.body_state = {k: v.clone() for k, v in initial_body_state_dict.items()}
        self.global_grads: Optional[List[torch.Tensor]] = None
        self.lr = lr  # server-side learning rate (usually 1.0 for FedAvg)

    def aggregate(self, client_sparse_grads: List[Dict[str, torch.Tensor]]):
        """
        FedAvg-style aggregation of sparse body gradients.
        g_global = (1/N) Σ_i decompress(sparse_g_i)
        Then: body_params -= lr * g_global
        """
        n = len(client_sparse_grads)
        if n == 0:
            return

        # Average sparse gradients (zeros for missing entries → unbiased average)
        avg_grads = {}
        for name in client_sparse_grads[0]:
            stacked = torch.stack([sg[name] for sg in client_sparse_grads], dim=0)
            avg_grads[name] = stacked.mean(dim=0)

        # Store global gradient direction for alignment score computation next round
        self.global_grads = [avg_grads[n] for n in avg_grads]

        # Update body parameters
        for name in avg_grads:
            # body_state stores parameter tensors directly
            self.body_state[name] = self.body_state[name] - self.lr * avg_grads[name]

    def broadcast_body(self) -> dict:
        """Return current body state dict for clients to load."""
        return {f"body.{k}": v.clone() for k, v in self.body_state.items()}

    def get_global_grads(self) -> Optional[List[torch.Tensor]]:
        return self.global_grads
