#!/bin/bash
# Essential experiments only (5-6 runs, ~3 hours on RTX 4060 Laptop)
# Covers: C1 (F1 comparison), C2 (communication), A1+A2 (ablations)
# One seed only — sufficient for course paper.
#
# Usage: bash pfedad/experiments/run_essential.sh [quick|full]
# Mode:
#   quick  — stride=10, 30 rounds: ~15 min/run, 5 runs total ~75 min
#   full   — stride=1, 100 rounds: ~25 min/run, 5 runs total ~125 min (default)

set -e

DATA="data/"
OUT="results/"
SEED=42
MODE="${1:-full}"

if [ "$MODE" = "quick" ]; then
  CFG="pfedad/config/quick.yaml"
  echo "=== QUICK mode (stride=10, 30 rounds) ==="
else
  CFG="pfedad/config/default.yaml"
  echo "=== FULL mode (stride=1, 100 rounds) ==="
fi

mkdir -p $OUT

echo ""
echo "--- [1/5] Centralized TranAD (upper bound) ---"
python -m pfedad.experiments.run_centralized \
  --dataset msl --seed $SEED --data_dir $DATA --config $CFG --out $OUT

echo ""
echo "--- [2/5] FedAvg + TranAD (standard FL baseline) ---"
python -m pfedad.experiments.run_pfedad \
  --method fedavg --dataset msl --alpha 0.1 \
  --seed $SEED --data_dir $DATA --config $CFG --out $OUT

echo ""
echo "--- [3/5] PFed-AD (main method) ---"
python -m pfedad.experiments.run_pfedad \
  --method pfedad --dataset msl --alpha 0.1 \
  --seed $SEED --data_dir $DATA --config $CFG --out $OUT

echo ""
echo "--- [4/5] FedBABU (ablation A1: split-only, fixed k) ---"
python -m pfedad.experiments.run_pfedad \
  --method fedbabu --dataset msl --alpha 0.1 \
  --seed $SEED --data_dir $DATA --config $CFG --out $OUT

echo ""
echo "--- [5/5] PFed-AD fixed-k (ablation A2: no adaptive compression) ---"
python -m pfedad.experiments.run_pfedad \
  --method pfedad_fixed_k --dataset msl --alpha 0.1 \
  --seed $SEED --data_dir $DATA --config $CFG --out $OUT

echo ""
echo "=== Essential experiments complete. Summarizing... ==="
python -m pfedad.experiments.summarize_results --results_dir $OUT
