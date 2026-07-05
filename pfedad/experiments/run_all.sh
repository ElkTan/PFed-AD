#!/bin/bash
# Run all experiments from EXPERIMENT_PLAN.md in order.
# Usage: bash pfedad/experiments/run_all.sh
# Prerequisite: cd to 物联网期末论文/, activate venv, data/ already downloaded.

set -e

DATA="data/"
CFG="pfedad/config/default.yaml"
OUT="results/"
SEEDS="42 43 44"

echo "=== Step 1: Centralized baseline (upper bound) ==="
for DS in msl smap; do
  python -m pfedad.experiments.run_centralized --dataset $DS --data_dir $DATA --config $CFG --seed 42 --out $OUT
done

echo ""
echo "=== Step 2–3: FedAvg and PFed-AD main experiment (Block 1, alpha=0.1) ==="
for METHOD in fedavg pfedad; do
  for DS in msl smap; do
    for SEED in $SEEDS; do
      python -m pfedad.experiments.run_pfedad \
        --method $METHOD --dataset $DS --alpha 0.1 \
        --seed $SEED --data_dir $DATA --config $CFG --out $OUT
    done
  done
done

echo ""
echo "=== Block 1 complete baselines ==="
for METHOD in fedbabu liu2021; do
  for SEED in $SEEDS; do
    python -m pfedad.experiments.run_pfedad \
      --method $METHOD --dataset msl --alpha 0.1 \
      --seed $SEED --data_dir $DATA --config $CFG --out $OUT
  done
done

echo ""
echo "=== Block 3: Non-IID alpha sweep (PFed-AD + FedAvg) ==="
for METHOD in pfedad fedavg; do
  for ALPHA in 1.0 0.5; do   # alpha=0.1 already done above
    python -m pfedad.experiments.run_pfedad \
      --method $METHOD --dataset msl --alpha $ALPHA \
      --seed 42 --data_dir $DATA --config $CFG --out $OUT
  done
done

echo ""
echo "=== Block 4: Ablations (A2 fixed-k, A3 no-ef) ==="
for METHOD in pfedad_fixed_k pfedad_no_ef; do
  for SEED in $SEEDS; do
    python -m pfedad.experiments.run_pfedad \
      --method $METHOD --dataset msl --alpha 0.1 \
      --seed $SEED --data_dir $DATA --config $CFG --out $OUT
  done
done

echo ""
echo "=== All experiments complete. Results in $OUT ==="
