"""Batch runner for additional experiments: SMAP + multi-seed."""
import subprocess, sys, os

BASE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CONFIG_MSL  = os.path.join(BASE, "pfedad", "config", "quick.yaml")
CONFIG_SMAP = os.path.join(BASE, "pfedad", "config", "quick_smap.yaml")

jobs = [
    # ── SMAP α=0.1 core comparison ─────────────────────────────────────
    dict(method="pfedad",  dataset="smap", alpha=0.1, seed=42),
    dict(method="fedavg",  dataset="smap", alpha=0.1, seed=42),
    dict(method="fedbabu", dataset="smap", alpha=0.1, seed=42),
    # ── SMAP α-sweep ───────────────────────────────────────────────────
    dict(method="pfedad",  dataset="smap", alpha=0.5, seed=42),
    dict(method="fedavg",  dataset="smap", alpha=0.5, seed=42),
    dict(method="pfedad",  dataset="smap", alpha=1.0, seed=42),
    dict(method="fedavg",  dataset="smap", alpha=1.0, seed=42),
    # ── MSL multi-seed robustness ───────────────────────────────────────
    dict(method="pfedad",  dataset="msl",  alpha=0.1, seed=200),
    dict(method="fedavg",  dataset="msl",  alpha=0.1, seed=200),
]

def outfile(j):
    return os.path.join(BASE, "results",
        f"{j['method']}_{j['dataset']}_alpha{j['alpha']}_seed{j['seed']}.json")

def run_job(j):
    out = outfile(j)
    if os.path.exists(out):
        print(f"[SKIP] already exists: {os.path.basename(out)}")
        return
    is_smap = j["dataset"] == "smap"
    config = CONFIG_SMAP if is_smap else CONFIG_MSL
    cmd = [PY, "-m", "pfedad.experiments.run_pfedad",
           "--method",  j["method"],
           "--dataset", j["dataset"],
           "--alpha",   str(j["alpha"]),
           "--seed",    str(j["seed"]),
           "--config",  config,
           "--device",  "cpu",       # force CPU — avoids CUDA OOM for large datasets
           "--data_dir", os.path.join(BASE, "data"),
           "--out",      os.path.join(BASE, "results")]
    print(f"\n[RUN] {' '.join(cmd[-8:])}")
    result = subprocess.run(cmd, cwd=BASE, capture_output=False)
    if result.returncode != 0:
        print(f"[FAIL] returncode={result.returncode}")
    else:
        print(f"[OK]  saved to {os.path.basename(out)}")

if __name__ == "__main__":
    for j in jobs:
        run_job(j)
    print("\n=== All extra experiments done ===")
