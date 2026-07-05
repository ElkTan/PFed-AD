"""Evaluation metrics for anomaly detection.

Point-adjusted F1 (standard IIoT benchmark protocol):
  If any anomaly score in a contiguous anomaly segment exceeds the threshold,
  all points in that segment are marked as detected.
"""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from typing import Tuple


def pot_threshold(scores: np.ndarray, q: float = 1e-3) -> float:
    """
    Peak-Over-Threshold: fit GPD to top-q tail of scores and return threshold.
    Falls back to (mean + 3*std) if scipy is unavailable.
    """
    try:
        from scipy.stats import genpareto
        t0 = np.quantile(scores, 1 - q)
        excess = scores[scores > t0] - t0
        if len(excess) < 10:
            return float(np.quantile(scores, 0.99))
        c, loc, scale = genpareto.fit(excess, floc=0)
        threshold = t0 + scale / c * ((q ** (-c)) - 1) if c != 0 else t0 + scale * np.log(1 / q)
        return float(threshold)
    except Exception:
        return float(scores.mean() + 3 * scores.std())


def point_adjust(scores: np.ndarray, labels: np.ndarray, threshold: float
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Point-adjust predictions: if any prediction in an anomaly segment is 1,
    set all predictions in that segment to 1.
    """
    preds = (scores >= threshold).astype(int)
    adjusted = preds.copy()

    in_anomaly = False
    seg_start = 0
    for i in range(len(labels)):
        if labels[i] == 1 and not in_anomaly:
            in_anomaly = True
            seg_start = i
        elif labels[i] == 0 and in_anomaly:
            # Check if any prediction in [seg_start, i) is 1
            if preds[seg_start:i].any():
                adjusted[seg_start:i] = 1
            in_anomaly = False
    if in_anomaly and preds[seg_start:].any():
        adjusted[seg_start:] = 1

    return adjusted, preds


def evaluate(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float = None,
) -> dict:
    """
    Compute point-adjusted F1, Precision, Recall, AUROC.

    Args:
        scores: (T,) anomaly score per timestep
        labels: (T,) binary ground truth
        threshold: if None, use POT auto-threshold

    Returns dict with keys: f1, precision, recall, auroc, threshold
    """
    if threshold is None:
        threshold = pot_threshold(scores)

    adj_preds, raw_preds = point_adjust(scores, labels, threshold)

    f1 = f1_score(labels, adj_preds, zero_division=0)
    prec = precision_score(labels, adj_preds, zero_division=0)
    rec = recall_score(labels, adj_preds, zero_division=0)

    try:
        auroc = roc_auc_score(labels, scores)
    except ValueError:
        auroc = float("nan")

    return {
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "auroc": auroc,
        "threshold": threshold,
    }


class CommCounter:
    """Track cumulative communication bits across all clients and rounds."""

    def __init__(self, n_clients: int):
        self.n_clients = n_clients
        self.total_bits: int = 0
        self.per_round: list = []

    def record_round(self, bits_list: list):
        round_total = sum(bits_list)
        self.total_bits += round_total
        self.per_round.append(round_total)

    def total_mb(self) -> float:
        return self.total_bits / (8 * 1024 * 1024)

    def summary(self) -> dict:
        return {
            "total_bits": self.total_bits,
            "total_mb": self.total_mb(),
            "rounds": len(self.per_round),
            "avg_bits_per_round": (self.total_bits / max(1, len(self.per_round))),
        }
