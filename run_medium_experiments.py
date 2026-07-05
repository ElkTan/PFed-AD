"""
Medium-config experiments for PFed-AD paper strengthening.

Runs experiments sequentially (avoids GPU OOM from parallel CUDA contexts).
All results saved to results/medium/ to avoid overwriting quick results.

Estimated time per method (GPU): ~20-40 min (100 rounds, stride=5)

Usage:
  python run_medium_experiments.py                # all experiments
  python run_medium_experiments.py --only-msl     # skip SMAP
  python run_medium_experiments.py --skip-done    # skip already-done
  python run_medium_experiments.py --only pfedad,fedavg  # specific methods
  python run_medium_experiments.py --device cpu   # force CPU
"""

import argparse, json, os, subprocess, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = {
    "medium":      os.path.join(BASE, "pfedad", "config", "medium.yaml"),
    "medium_smap": os.path.join(BASE, "pfedad", "config", "medium_smap.yaml"),
}

OUT_DIR = os.path.join(BASE, "results", "medium")

# ── Experiment plan ─────────────────────────────────────────────────────────────
# Each entry: (method, dataset, alpha, config_key)
# Result saved to OUT_DIR/{method}_{dataset}_alpha{alpha}_seed{seed}.json

EXPERIMENTS = [
    # ── MSL main results (α=0.1) — all key methods ────────────────────
    ("pfedad",   "msl", 0.1, "medium"),
    ("fedavg",   "msl", 0.1, "medium"),
    ("fedbabu",  "msl", 0.1, "medium"),
    ("ditto",    "msl", 0.1, "medium"),   # personalized FL (new baseline)
    ("local",    "msl", 0.1, "medium"),   # no federation (shows FL benefit)
    ("scaffold", "msl", 0.1, "medium"),   # drift-corrected FL (new baseline)
    # ── MSL α-sweep ───────────────────────────────────────────────────
    ("pfedad",   "msl", 0.5, "medium"),
    ("fedavg",   "msl", 0.5, "medium"),
    ("pfedad",   "msl", 1.0, "medium"),
    ("fedavg",   "msl", 1.0, "medium"),
    # ── SMAP cross-dataset validation ─────────────────────────────────
    ("pfedad",   "smap", 0.1, "medium_smap"),
    ("fedavg",   "smap", 0.1, "medium_smap"),
    ("fedbabu",  "smap", 0.1, "medium_smap"),
]


def result_path(method, dataset, alpha, seed):
    fname = f"{method}_{dataset}_alpha{alpha}_seed{seed}.json"
    return os.path.join(OUT_DIR, fname)


def run_one(method, dataset, alpha, config_key, device, seed):
    config = CONFIGS[config_key]
    out = result_path(method, dataset, alpha, seed)
    tag = f"{method}_{dataset}_alpha{alpha}"

    cmd = [
        sys.executable, "-m", "pfedad.experiments.run_pfedad",
        "--method",  method,
        "--dataset", dataset,
        "--alpha",   str(alpha),
        "--config",  config,
        "--data_dir", os.path.join(BASE, "data"),
        "--out",     OUT_DIR,        # directory, filename auto-generated
        "--device",  device,
        "--seed",    str(seed),
    ]

    print(f"\n{'='*60}")
    print(f"[{tag}] Starting (config={config_key})...")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=BASE)
    elapsed = time.time() - t0
    ok = proc.returncode == 0

    if ok:
        print(f"[{tag}] OK Done in {elapsed/60:.1f} min -> {out}")
    else:
        print(f"[{tag}] FAILED (code={proc.returncode}) after {elapsed/60:.1f} min")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed",   type=int, default=42)
    ap.add_argument("--skip-done",  action="store_true")
    ap.add_argument("--only-msl",   action="store_true", help="Skip SMAP")
    ap.add_argument("--only",       default=None, help="Comma-sep method names to run")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Output dir: {OUT_DIR}")

    exps = list(EXPERIMENTS)
    if args.only_msl:
        exps = [e for e in exps if e[1] != "smap"]
    if args.only:
        keep = set(args.only.split(","))
        exps = [e for e in exps if e[0] in keep]

    print(f"Running {len(exps)} experiments | device={args.device} | seed={args.seed}")

    summary = []
    for method, dataset, alpha, cfg_key in exps:
        rpath = result_path(method, dataset, alpha, args.seed)
        tag = f"{method}_{dataset}_alpha{alpha}"

        if args.skip_done and os.path.exists(rpath):
            print(f"[{tag}] SKIP (already done: {rpath})")
            summary.append((tag, "skipped"))
            continue

        ok = run_one(method, dataset, alpha, cfg_key, args.device, args.seed)
        summary.append((tag, "ok" if ok else "FAILED"))

    print("\n" + "="*60)
    print("SUMMARY:")
    for tag, status in summary:
        icon = {"ok": "OK", "skipped": "-", "FAILED": "FAIL"}.get(status, "?")
        print(f"  {icon} {tag}: {status}")


if __name__ == "__main__":
    main()
