"""PFed-AD main experiment + all baselines.

Supports --method pfedad | fedavg | fedbabu | liu2021 | scaffold | ditto | local
Usage:
  python -m pfedad.experiments.run_pfedad --method pfedad --dataset msl \
         --alpha 0.1 --seed 42 --data_dir data/ --out results/
"""

import argparse
import copy
import json
import os
import torch
import numpy as np
import yaml
from tqdm import tqdm
from typing import List

from ..models.tranad import build_model, PFedADModel
from ..data.download_datasets import load_dataset
from ..data.federated_split import make_client_datasets, make_test_windows
from ..federation.client import FedClient
from ..federation.server import FedServer
from ..federation.variants import ScaffoldClient, DittoClient, LocalClient
from ..utils.metrics import evaluate, CommCounter

ALL_METHODS = ["pfedad", "fedavg", "fedbabu", "liu2021",
               "scaffold", "ditto", "local",
               "pfedad_no_ef", "pfedad_fixed_k"]


# ── Variants ──────────────────────────────────────────────────────────────────

def make_client(client_id, n_sensors, cfg, device, method):
    """Build a client with method-specific config."""
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    # Variants that use non-FedClient classes
    if method == "scaffold":
        return ScaffoldClient(client_id, n_sensors, model_cfg, train_cfg, device)
    if method == "ditto":
        return DittoClient(client_id, n_sensors, model_cfg, train_cfg, device)
    if method == "local":
        return LocalClient(client_id, n_sensors, model_cfg, train_cfg, device)

    comp_cfg = dict(cfg["compression"])  # copy for FedClient variants

    if method == "fedavg":
        # No compression: transmit full body (k_min=k_max=1.0, no error feedback)
        comp_cfg["k_min"] = 1.0
        comp_cfg["k_max"] = 1.0
        comp_cfg["use_error_feedback"] = False
    elif method == "fedbabu":
        # Body/head split + fixed Top-k 20%, no adaptive α
        comp_cfg["k_min"] = 0.20
        comp_cfg["k_max"] = 0.20
        comp_cfg["use_error_feedback"] = False
    elif method == "liu2021":
        # Fixed Top-k 10% on full model (simulated as body only here for fair split)
        comp_cfg["k_min"] = 0.10
        comp_cfg["k_max"] = 0.10
        comp_cfg["use_error_feedback"] = False
    elif method == "pfedad":
        # Adaptive k_min=10%, k_max=50%, error feedback on
        comp_cfg["use_error_feedback"] = True
    elif method == "pfedad_no_ef":
        comp_cfg["use_error_feedback"] = False
    elif method == "pfedad_fixed_k":
        k_mean = (comp_cfg["k_min"] + comp_cfg["k_max"]) / 2
        comp_cfg["k_min"] = k_mean
        comp_cfg["k_max"] = k_mean
        comp_cfg["use_error_feedback"] = True

    return FedClient(
        client_id=client_id,
        n_sensors=n_sensors,
        model_cfg=cfg["model"],
        train_cfg=cfg["train"],
        compression_cfg=comp_cfg,
        device=device,
    )


# ── Main training loop ─────────────────────────────────────────────────────────

def run_experiment(args):
    if hasattr(args, "device") and args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Method: {args.method} | Dataset: {args.dataset.upper()} "
          f"| alpha={args.alpha} | seed={args.seed}")

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Override alpha from args
    cfg["data"]["dirichlet_alpha"] = args.alpha
    # Merge fl.local_epochs into train section so clients can access it uniformly
    cfg["train"]["local_epochs"] = cfg["fl"]["local_epochs"]

    train_data, test_data, labels = load_dataset(args.dataset, args.data_dir)
    n_sensors = train_data.shape[1]

    # Global normalization stats (use full train set)
    train_mean = train_data.mean(axis=0)
    train_std = train_data.std(axis=0) + 1e-8

    stride = cfg["data"].get("stride", 1)

    # Create per-client datasets (Dirichlet partitioning, GLOBAL normalization)
    client_windows = make_client_datasets(
        train_data,
        window_size=cfg["data"]["window_size"],
        n_clients=cfg["fl"]["num_clients"],
        alpha=args.alpha,
        stride=stride,
        seed=args.seed,
        global_mean=train_mean,
        global_std=train_std,
    )
    print(f"Client sizes: {[len(w) for w in client_windows]}")

    # Test set (shared evaluation, same normalization)
    x_test, test_labels = make_test_windows(
        test_data, labels,
        window_size=cfg["data"]["window_size"],
        stride=stride,
        train_mean=train_mean,
        train_std=train_std,
    )

    # Initialize clients and server
    torch.manual_seed(args.seed)
    clients: List[FedClient] = [
        make_client(i, n_sensors, cfg, device, args.method)
        for i in range(cfg["fl"]["num_clients"])
    ]
    for i, client in enumerate(clients):
        client.set_data(client_windows[i])

    # Server holds initial body state (from client 0's random init)
    init_body_sd = {k: v.clone()
                    for k, v in clients[0].model.body.state_dict().items()}
    server = FedServer(init_body_sd, lr=1.0)

    # Broadcast initial body to all clients
    body_broadcast = server.broadcast_body()
    for client in clients:
        client.receive_body(body_broadcast)
        client.global_body_grads = None  # no history yet

    comm_counter = CommCounter(cfg["fl"]["num_clients"])
    best_f1 = 0.0
    log = []

    for round_t in tqdm(range(cfg["fl"]["num_rounds"]), desc="FL Rounds"):
        # Each client trains locally, returns compressed body grads
        all_sparse_grads = []
        round_bits = []
        round_alphas = []

        for client in clients:
            sparse_grads, alpha = client.local_train()
            all_sparse_grads.append(sparse_grads)
            round_bits.append(client.total_bits_sent)  # cumulative
            round_alphas.append(alpha)

        # Estimate round bits (delta from last round)
        comm_counter.record_round(round_bits)

        # Server aggregates body gradients
        server.aggregate(all_sparse_grads)
        new_body = server.broadcast_body()
        global_grads = server.get_global_grads()

        # Broadcast updated body + global gradient direction to clients
        for client in clients:
            client.receive_body(new_body)
            client.global_body_grads = global_grads

        # Evaluate periodically
        if (round_t + 1) % cfg["log"]["log_interval"] == 0 or round_t == cfg["fl"]["num_rounds"] - 1:
            # Aggregate scores from all clients (simple average)
            client_scores = []
            for client in clients:
                s = client.evaluate(x_test)  # (N_windows, W)
                client_scores.append(s.mean(dim=1).cpu().numpy())  # (N_windows,)
            avg_scores = np.mean(client_scores, axis=0)
            metrics = evaluate(avg_scores, test_labels)

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]

            log.append({
                "round": round_t + 1,
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "comm_mb": comm_counter.total_mb(),
                "avg_alpha": float(np.mean(round_alphas)),
            })
            tqdm.write(f"  Round {round_t+1:3d} | F1={metrics['f1']:.4f} | "
                       f"comm={comm_counter.total_mb():.2f}MB | "
                       f"avg_α={np.mean(round_alphas):.3f}")

    # Final evaluation
    client_scores = []
    for client in clients:
        s = client.evaluate(x_test).mean(dim=1).cpu().numpy()
        client_scores.append(s)
    final_scores = np.mean(client_scores, axis=0)
    final_metrics = evaluate(final_scores, test_labels)

    result = {
        "method": args.method,
        "dataset": args.dataset,
        "alpha": args.alpha,
        "seed": args.seed,
        "f1": final_metrics["f1"],
        "precision": final_metrics["precision"],
        "recall": final_metrics["recall"],
        "auroc": final_metrics["auroc"],
        "threshold": final_metrics["threshold"],
        "comm_mb": comm_counter.total_mb(),
        "comm_summary": comm_counter.summary(),
        "best_f1": best_f1,
        "training_log": log,
    }

    print(f"\n{'='*60}")
    print(f"Method: {args.method} | Dataset: {args.dataset.upper()} | α={args.alpha} | seed={args.seed}")
    print(f"  F1={final_metrics['f1']:.4f}  P={final_metrics['precision']:.4f}  "
          f"R={final_metrics['recall']:.4f}  AUROC={final_metrics['auroc']:.4f}")
    print(f"  Total comm: {comm_counter.total_mb():.2f} MB")

    os.makedirs(args.out, exist_ok=True)
    fname = os.path.join(
        args.out,
        f"{args.method}_{args.dataset}_alpha{args.alpha}_seed{args.seed}.json"
    )
    with open(fname, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {fname}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="pfedad", choices=ALL_METHODS)
    parser.add_argument("--dataset", default="msl", choices=["msl", "smap"])
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Dirichlet alpha for non-IID partitioning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--config", default="pfedad/config/default.yaml")
    parser.add_argument("--out", default="results/")
    parser.add_argument("--device", default="", help="Force device: cpu or cuda")
    run_experiment(parser.parse_args())
