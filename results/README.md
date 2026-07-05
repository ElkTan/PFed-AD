# Experiment results

All files are JSON records emitted directly by the experiment entry points.

- `results/medium/`: 100-round MSL experiments used for the main comparison,
  alpha sweep, and training-dynamics figures.
- `results/*.json`: quick experiments, ablations, the centralized reference,
  the second-seed check, and the available SMAP run.

Each federated record contains the method, dataset, Dirichlet alpha, seed,
final metrics, best F1, total communication, and periodic training log.

