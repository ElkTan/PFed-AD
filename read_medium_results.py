"""Parse medium experiment results and print a summary table."""
import json, os, glob

RESULTS_DIR = "results/medium"

methods_order = ["pfedad", "fedavg", "fedbabu", "ditto", "local", "scaffold",
                 "pfedad_no_ef", "pfedad_fixed_k"]

def load_results(dataset="msl", alpha=0.1, seed=42):
    rows = []
    files = glob.glob(f"{RESULTS_DIR}/*_{dataset}_alpha{alpha}_seed{seed}.json")
    for fpath in files:
        with open(fpath) as f:
            d = json.load(f)
        rows.append(d)

    # Sort by method order
    def sort_key(d):
        try:
            return methods_order.index(d["method"])
        except ValueError:
            return 99
    rows.sort(key=sort_key)
    return rows

def print_table(rows):
    print(f"{'Method':<15} {'best_F1':>8} {'F1@100':>8} {'AUROC':>7} {'Comm(MB)':>10} {'vs FedAvg':>10}")
    print("-" * 65)

    fedavg_comm = None
    for d in rows:
        if d["method"] == "fedavg":
            fedavg_comm = d["comm_mb"]
            break

    for d in rows:
        method = d["method"]
        f1_final = d.get("f1", 0)
        best_f1 = d.get("best_f1", f1_final)
        auroc = d.get("auroc", 0)
        comm = d.get("comm_mb", 0)

        vs_fedavg = ""
        if fedavg_comm and fedavg_comm > 0 and method != "fedavg":
            savings = (fedavg_comm - comm) / fedavg_comm * 100
            vs_fedavg = f"{savings:+.1f}%"

        print(f"{method:<15} {best_f1:>8.4f} {f1_final:>8.4f} {auroc:>7.4f} {comm:>10.1f} {vs_fedavg:>10}")

if __name__ == "__main__":
    print("\n=== MSL α=0.1 (100 rounds) ===")
    rows = load_results("msl", 0.1)
    if rows:
        print_table(rows)
    else:
        print("  No results yet.")

    print("\n=== MSL α-sweep (100 rounds) ===")
    print(f"{'Method':<15} {'α':>5} {'best_F1':>8} {'AUROC':>7} {'Comm(MB)':>10}")
    print("-" * 50)
    for alpha in [0.1, 0.5, 1.0]:
        for method in ["pfedad", "fedavg"]:
            fpath = f"{RESULTS_DIR}/{method}_msl_alpha{alpha}_seed42.json"
            if os.path.exists(fpath):
                with open(fpath) as f:
                    d = json.load(f)
                best_f1 = d.get("best_f1", d.get("f1", 0))
                print(f"{method:<15} {alpha:>5} {best_f1:>8.4f} {d['auroc']:>7.4f} {d['comm_mb']:>10.1f}")
