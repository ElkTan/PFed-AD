"""Adaptive Top-k compression with error feedback for PFed-AD.

Core mechanism:
  α_i = (1 + cos(g_i, g_global)) / 2          [gradient alignment score]
  k_i = k_min + round((k_max - k_min) * (1 - α_i))  [adaptive sparsity]
  error feedback: e += g; sparse = topk(e, k); e -= sparse
"""

import torch
import math
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class ErrorBuffer:
    """Per-client error accumulation buffer for Top-k feedback."""
    buffers: dict = field(default_factory=dict)  # param_name -> tensor

    def accumulate(self, grads: dict) -> dict:
        """Add current gradients to accumulated error; return e + g."""
        result = {}
        for name, g in grads.items():
            if name not in self.buffers:
                self.buffers[name] = torch.zeros_like(g)
            self.buffers[name] = self.buffers[name] + g
            result[name] = self.buffers[name].clone()
        return result

    def subtract(self, sparse_grads: dict):
        """Remove transmitted components from accumulated error."""
        for name, sg in sparse_grads.items():
            if name in self.buffers:
                self.buffers[name] = self.buffers[name] - sg

    def reset(self):
        self.buffers.clear()


def cosine_similarity_flat(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    """Compute cosine similarity between two gradient vectors (list of tensors)."""
    a_flat = torch.cat([t.flatten() for t in a])
    b_flat = torch.cat([t.flatten() for t in b])
    norm_a = a_flat.norm()
    norm_b = b_flat.norm()
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return (a_flat * b_flat).sum().item() / (norm_a * norm_b).item()


def compute_alignment_score(
    local_grads: List[torch.Tensor],
    global_grads: Optional[List[torch.Tensor]],
    ema_beta: float = 0.0,
    prev_alpha: float = 0.5,
) -> float:
    """
    α_i = (1 + cosθ(g_i, g_global)) / 2 ∈ [0, 1].
    Returns 0.5 if no global reference (first round).
    Optionally applies EMA smoothing.
    """
    if global_grads is None:
        return 0.5

    cos = cosine_similarity_flat(local_grads, global_grads)
    alpha = (1.0 + cos) / 2.0
    alpha = max(0.0, min(1.0, alpha))  # numerical clamp

    if ema_beta > 0.0:
        alpha = ema_beta * prev_alpha + (1.0 - ema_beta) * alpha

    return alpha


def compute_k(alpha: float, k_min: float, k_max: float, total_params: int) -> int:
    """k_i = round(k_min + (k_max - k_min) * (1 - alpha)) * total_params."""
    ratio = k_min + (k_max - k_min) * (1.0 - alpha)
    k = int(round(ratio * total_params))
    k = max(1, min(k, total_params))
    return k


def sparse_topk(tensor: torch.Tensor, k: int) -> torch.Tensor:
    """Return sparse tensor keeping top-k absolute values, zeroing the rest."""
    flat = tensor.flatten()
    if k >= flat.numel():
        return tensor.clone()
    _, indices = torch.topk(flat.abs(), k, sorted=False)
    mask = torch.zeros_like(flat)
    mask[indices] = 1.0
    return (flat * mask).reshape(tensor.shape)


def compress_gradients(
    grads: dict,
    alpha: float,
    k_min: float,
    k_max: float,
    error_buffer: ErrorBuffer,
    use_error_feedback: bool = True,
) -> Tuple[dict, dict, int]:
    """
    Full compression pipeline for one client per round.

    Returns:
        sparse_grads: dict of compressed (sparse) gradients to transmit
        indices_map:  dict of nonzero indices (for efficient transmission accounting)
        total_bits:   approximate bits transmitted (k × 32 per parameter tensor)
    """
    total_params = sum(g.numel() for g in grads.values())
    k = compute_k(alpha, k_min, k_max, total_params)

    if use_error_feedback:
        accumulated = error_buffer.accumulate(grads)
    else:
        accumulated = grads

    # Apply Top-k globally (across all body parameter tensors flattened)
    all_flat = torch.cat([accumulated[n].flatten() for n in accumulated])
    _, top_indices = torch.topk(all_flat.abs(), k, sorted=False)
    global_mask = torch.zeros_like(all_flat)
    global_mask[top_indices] = 1.0

    # Distribute mask back to individual tensors
    sparse_grads = {}
    indices_map = {}
    offset = 0
    for name, g in accumulated.items():
        sz = g.numel()
        local_mask = global_mask[offset: offset + sz].reshape(g.shape)
        sparse_grads[name] = g * local_mask
        indices_map[name] = local_mask.bool()
        offset += sz

    if use_error_feedback:
        error_buffer.subtract(sparse_grads)

    total_bits = k * 32  # 32-bit floats
    return sparse_grads, indices_map, total_bits
