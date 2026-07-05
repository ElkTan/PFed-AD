"""Step 1: Centralized TranAD baseline (ideal upper bound).

All training data visible, no federation, no compression.
Usage:
  python -m pfedad.experiments.run_centralized --dataset msl --data_dir data/ --seed 42
"""

import argparse
import json
import os
import torch
import numpy as np
import yaml
from tqdm import tqdm

from ..models.tranad import build_model
from ..data.download_datasets import load_dataset
from ..data.federated_split import sliding_windows, make_test_windows
from ..utils.metrics import evaluate, CommCounter


def run_centralized(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    train_data, test_data, labels = load_dataset(args.dataset, args.data_dir)
    n_sensors = train_data.shape[1]

    # Normalize using global train statistics
    mean = train_data.mean(axis=0, keepdims=True)
    std = train_data.std(axis=0, keepdims=True) + 1e-8
    train_norm = (train_data - mean) / std

    W = cfg["data"]["window_size"]
    stride = cfg["data"].get("stride", 1)
    train_windows = sliding_windows(train_norm, W, stride=stride)
    x_train = torch.tensor(train_windows, dtype=torch.float32)
    x_test, test_labels = make_test_windows(
        test_data, labels, W, stride=stride,
        train_mean=mean[np.newaxis, :],   # (1, S) → broadcasts to (N, W, S)
        train_std=std[np.newaxis, :],
    )

    torch.manual_seed(args.seed)
    model = build_model(n_sensors, cfg["model"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(x_train), batch_size=cfg["train"]["batch_size"],
                        shuffle=True, drop_last=True)

    # Match centralized epochs to FL total local updates for fair comparison
    n_epochs = cfg["fl"]["num_rounds"] * cfg["fl"]["local_epochs"]
    print(f"Training centralized model for {n_epochs} epochs "
          f"({len(x_train)} windows, stride={stride})...")
    for epoch in tqdm(range(n_epochs)):
        model.train()
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = model.reconstruction_loss(xb)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    all_scores = []
    bs = cfg["train"]["batch_size"]
    for i in range(0, len(x_test), bs):
        xb = x_test[i: i + bs].to(device)
        s = model.anomaly_score(xb).mean(dim=1).cpu().numpy()  # (B,)
        all_scores.append(s)
    scores = np.concatenate(all_scores)

    results = evaluate(scores, test_labels)
    results["method"] = "centralized"
    results["dataset"] = args.dataset
    results["seed"] = args.seed
    results["comm_mb"] = 0.0  # no communication

    print(f"\nCentralized TranAD — {args.dataset.upper()}")
    print(f"  F1={results['f1']:.4f}  P={results['precision']:.4f}  "
          f"R={results['recall']:.4f}  AUROC={results['auroc']:.4f}")

    os.makedirs(args.out, exist_ok=True)
    fname = os.path.join(args.out, f"centralized_{args.dataset}_seed{args.seed}.json")
    with open(fname, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {fname}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="msl", choices=["msl", "smap"])
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--config", default="pfedad/config/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/")
    run_centralized(parser.parse_args())
