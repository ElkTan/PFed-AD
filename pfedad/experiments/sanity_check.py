"""Sanity check: 2 FL rounds, synthetic data, no real dataset needed.

Verifies the full pipeline runs without errors:
  - Model forward/backward
  - Gradient alignment score + adaptive Top-k + error feedback
  - FedAvg server aggregation
  - SCAFFOLD / Ditto variants
  - Anomaly score computation + point-adjusted F1

Usage:
  python -m pfedad.experiments.sanity_check
"""

import torch
import numpy as np
import sys

from ..models.tranad import build_model
from ..federation.client import FedClient
from ..federation.server import FedServer
from ..federation.variants import ScaffoldClient, DittoClient, LocalClient
from ..utils.metrics import evaluate, CommCounter

N_CLIENTS = 3
N_SENSORS = 10
WINDOW_SIZE = 20
N_WINDOWS_PER_CLIENT = 50
N_ROUNDS = 2
BATCH = 16

MODEL_CFG = dict(d_model=32, n_heads=2, n_encoder_layers=1,
                 d_ff=64, dropout=0.0, head_hidden=32)
TRAIN_CFG = dict(lr=1e-3, weight_decay=0.0, batch_size=BATCH, local_epochs=1)
COMP_CFG = dict(k_min=0.1, k_max=0.5, ema_beta=0.0, use_error_feedback=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_synthetic_data():
    """Random windows + binary labels."""
    x = torch.randn(N_WINDOWS_PER_CLIENT, WINDOW_SIZE, N_SENSORS)
    return x


def run_pfedad_sanity():
    print("  [PFed-AD] ", end="", flush=True)
    clients = [
        FedClient(i, N_SENSORS, MODEL_CFG, TRAIN_CFG, COMP_CFG, device)
        for i in range(N_CLIENTS)
    ]
    for c in clients:
        c.set_data(make_synthetic_data())

    init_body = {k: v.clone() for k, v in clients[0].model.body.state_dict().items()}
    server = FedServer(init_body)
    body_bcast = server.broadcast_body()
    for c in clients:
        c.receive_body(body_bcast)

    for r in range(N_ROUNDS):
        grads_list = []
        for c in clients:
            sg, alpha = c.local_train()
            grads_list.append(sg)
        server.aggregate(grads_list)
        new_body = server.broadcast_body()
        for c in clients:
            c.receive_body(new_body)
            c.global_body_grads = server.get_global_grads()

    # Anomaly scoring
    x_test = torch.randn(20, WINDOW_SIZE, N_SENSORS)
    labels = np.random.randint(0, 2, size=20)
    scores = clients[0].evaluate(x_test).mean(dim=1).cpu().numpy()
    metrics = evaluate(scores, labels)
    assert 0.0 <= metrics["f1"] <= 1.0
    print(f"F1={metrics['f1']:.3f} OK")


def run_scaffold_sanity():
    print("  [SCAFFOLD] ", end="", flush=True)
    clients = [
        ScaffoldClient(i, N_SENSORS, MODEL_CFG, TRAIN_CFG, device)
        for i in range(N_CLIENTS)
    ]
    for c in clients:
        c.set_data(make_synthetic_data())

    init_body = {k: v.clone() for k, v in clients[0].model.body.state_dict().items()}
    server = FedServer(init_body)
    body_bcast = server.broadcast_body()
    for c in clients:
        c.receive_body(body_bcast)

    # Global control variate starts at zero
    global_c = {k: torch.zeros_like(v) for k, v in init_body.items()}
    for c in clients:
        c.receive_global_control(global_c)

    for _ in range(N_ROUNDS):
        grads_list = []
        for c in clients:
            sg, _ = c.local_train()
            grads_list.append(sg)
        server.aggregate(grads_list)
        new_body = server.broadcast_body()
        for c in clients:
            c.receive_body(new_body)

    print("OK")


def run_ditto_sanity():
    print("  [Ditto]    ", end="", flush=True)
    clients = [
        DittoClient(i, N_SENSORS, MODEL_CFG, TRAIN_CFG, device)
        for i in range(N_CLIENTS)
    ]
    for c in clients:
        c.set_data(make_synthetic_data())

    init_body = {k: v.clone() for k, v in clients[0].model.body.state_dict().items()}
    server = FedServer(init_body)
    body_bcast = server.broadcast_body()
    for c in clients:
        c.receive_body(body_bcast)

    for _ in range(N_ROUNDS):
        grads_list = []
        for c in clients:
            sg, _ = c.local_train()
            grads_list.append(sg)
        server.aggregate(grads_list)
        new_body = server.broadcast_body()
        for c in clients:
            c.receive_body(new_body)

    print("OK")


def run_local_sanity():
    print("  [Local]    ", end="", flush=True)
    clients = [
        LocalClient(i, N_SENSORS, MODEL_CFG, TRAIN_CFG, device)
        for i in range(N_CLIENTS)
    ]
    for c in clients:
        c.set_data(make_synthetic_data())
    for _ in range(N_ROUNDS):
        for c in clients:
            c.local_train()
    print("OK")


if __name__ == "__main__":
    print(f"Sanity check on {device}")
    try:
        run_pfedad_sanity()
        run_scaffold_sanity()
        run_ditto_sanity()
        run_local_sanity()
        print("\nAll sanity checks PASSED")
    except Exception as e:
        import traceback
        print(f"\nSANITY FAILED: {e}")
        traceback.print_exc()
        sys.exit(1)
