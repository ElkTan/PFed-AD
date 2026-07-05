"""Aggregate JSON result files into summary tables for the paper.

Usage:
  python -m pfedad.experiments.summarize_results --results_dir results/
"""

import os
import json
import argparse
import numpy as np
from collections import defaultdict


def load_results(results_dir: str):
    records = []
    for fname in os.listdir(results_dir):
        if fname.endswith(".json"):
            with open(os.path.join(results_dir, fname)) as f:
                records.append(json.load(f))
    return records


def group_mean_std(records, key_fields, value_fields):
    groups = defaultdict(list)
    for r in records:
        key = tuple(r.get(f) for f in key_fields)
        groups[key].append({v: r.get(v) for v in value_fields})

    rows = []
    for key, vals in sorted(groups.items()):
        row = dict(zip(key_fields, key))
        for v in value_fields:
            nums = [x[v] for x in vals if x[v] is not None]
            if nums:
                row[f"{v}_mean"] = np.mean(nums)
                row[f"{v}_std"] = np.std(nums)
        rows.append(row)
    return rows


def print_table(rows, cols):
    header = " | ".join(f"{c:20s}" for c in cols)
    print(header)
    print("-" * len(header))
    for row in rows:
        line = " | ".join(f"{str(row.get(c, '—')):20s}" for c in cols)
        print(line)


def main(args):
    records = load_results(args.results_dir)
    if not records:
        print(f"No .json files found in {args.results_dir}")
        return

    print("\n=== Block 1: Main Results (F1) ===")
    main_rows = group_mean_std(
        [r for r in records if r.get("alpha") == 0.1],
        key_fields=["method", "dataset"],
        value_fields=["f1", "precision", "recall", "comm_mb"],
    )
    for row in main_rows:
        f1 = f"{row.get('f1_mean', 0):.4f}±{row.get('f1_std', 0):.4f}"
        comm = f"{row.get('comm_mb_mean', 0):.1f}MB"
        print(f"  {row['method']:20s} {row['dataset']:6s}  F1={f1}  Comm={comm}")

    print("\n=== Block 3: Alpha Sweep (F1 vs non-IID) ===")
    sweep_rows = group_mean_std(
        [r for r in records if r.get("method") in ("pfedad", "fedavg")],
        key_fields=["method", "dataset", "alpha"],
        value_fields=["f1"],
    )
    for row in sweep_rows:
        f1 = f"{row.get('f1_mean', 0):.4f}±{row.get('f1_std', 0):.4f}"
        print(f"  {row['method']:20s} α={row['alpha']}  F1={f1}")

    print("\n=== Block 4: Ablations ===")
    ablation_rows = group_mean_std(
        [r for r in records if r.get("method") in
         ("pfedad", "pfedad_fixed_k", "pfedad_no_ef", "fedavg")
         and r.get("alpha") == 0.1 and r.get("dataset") == "msl"],
        key_fields=["method"],
        value_fields=["f1", "comm_mb"],
    )
    for row in ablation_rows:
        f1 = f"{row.get('f1_mean', 0):.4f}±{row.get('f1_std', 0):.4f}"
        comm = f"{row.get('comm_mb_mean', 0):.1f}MB"
        print(f"  {row['method']:25s}  F1={f1}  Comm={comm}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/")
    main(parser.parse_args())
