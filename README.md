# PFed-AD

PFed-AD is a personalized federated anomaly-detection framework for
multivariate Industrial IoT time series. It combines:

1. a globally shared Transformer encoder with client-specific reconstruction
   heads;
2. gradient-alignment-aware adaptive Top-k communication; and
3. local error feedback for sparsification residuals.

The repository contains the implementation, experiment configurations,
reproduction scripts, plotting sources, and the JSON results used in the
course paper. Raw MSL/SMAP data are not redistributed.

## Repository structure

```text
pfedad/
  compression/      Adaptive Top-k and error feedback
  config/           Quick and 100-round experiment configurations
  data/             Dataset loading, partitioning, and synthetic-data tools
  experiments/      Training, baseline, sanity-check, and summary entry points
  federation/       Clients, server aggregation, and FL variants
  models/           Transformer reconstruction model
  utils/            Metrics and communication accounting
figures/             Reproducible plotting sources and exported figures
results/             Machine-readable experiment results
run_medium_experiments.py
run_extra_experiments.py
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch installation may need to be adjusted for the local CUDA version. See
the official PyTorch installation instructions when GPU support is required.

## Dataset setup

Place MSL or SMAP arrays under the following structure:

```text
data/
  MSL/
    MSL_train.npy
    MSL_test.npy
    MSL_test_label.npy
  SMAP/
    SMAP_train.npy
    SMAP_test.npy
    SMAP_test_label.npy
```

Detailed download options are documented in
[`pfedad/data/README_DATA.md`](pfedad/data/README_DATA.md).

To test the data pipeline without downloading a dataset:

```bash
python -m pfedad.data.synthetic_data --dataset all --out data/
```

## Quick verification

The sanity check uses generated tensors and does not require MSL or SMAP:

```bash
python -m pfedad.experiments.sanity_check
```

## Reproducing experiments

Run one method:

```bash
python -m pfedad.experiments.run_pfedad \
  --method pfedad \
  --dataset msl \
  --alpha 0.1 \
  --seed 42 \
  --data_dir data/ \
  --config pfedad/config/medium.yaml \
  --out results/medium/
```

Supported methods include `pfedad`, `fedavg`, `fedbabu`, `scaffold`, `ditto`,
`local`, `pfedad_no_ef`, and `pfedad_fixed_k`.

Run the 100-round experiment suite sequentially:

```bash
python run_medium_experiments.py --only-msl --skip-done
```

Summarize saved JSON files:

```bash
python read_medium_results.py
python -m pfedad.experiments.summarize_results --results_dir results/
```

## Main result snapshot

On MSL with 10 clients, Dirichlet alpha 0.1, seed 42, and 100 federated
rounds, PFed-AD and FedAvg obtain the same best PA-F1 of 0.0834. PFed-AD uses
5161 MB total communication versus 19948 MB for FedAvg, a 74.1% reduction.
The complete machine-readable records are under `results/medium/`.

## Regenerating figures

Run from the repository root:

```bash
python figures/gen_figures.py
python figures/gen_conv_curve.py
```

Vector PDF outputs and PNG previews are stored in `figures/`.

# PFed-AD
