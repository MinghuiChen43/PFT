# PFT Architecture

This note gives a concise view of how PFT is structured and how the main pieces work together for personalized federated learning.

## Overview

- Coordinator/clients pattern with an event-driven callback system for algorithms.
- Hydra drives configuration; the default setup runs CIFAR-10 with a ResNet-18 backbone.
- Callbacks encapsulate algorithm logic (e.g., FedProx, FedRep, FedBABU, FedDyn, FedCBT, FedST, APFL, FedSoup, LocalSuperiorSoup, LPFT, BTFT, FedSelect).

### High-Level Diagram

```
┌─────────────────────────────────────────┐
│ main.py                                  │
│ - Hydra config                           │
│ - algo_factory                           │
│ - trainer init                           │
└───────────────┬─────────────────────────┘
                │
        ┌───────▼────────┐
        │ CoordTrainer    │
        │ - orchestrates  │
        │ - aggregates    │
        └───┬─────────────┘
            │ selected clients
    ┌───────▼───────┐    ...    ┌────────▼────────┐
    │ Client i      │           │ Client j        │
    │ - data loader │           │ - data loader   │
    │ - optimizer   │           │ - optimizer     │
    └───────┬───────┘           └────────┬────────┘
            │ triggers callbacks          │
            ▼                              ▼
        ┌────────────┐                 ┌────────────┐
        │ Callbacks   │                │ Callbacks   │
        └────────────┘                 └────────────┘
```

## Core Components

- **Coordinator** (`src/pft/trainer/coord_trainer.py`): drives rounds, sampling, aggregation, and evaluation; dispatches events to callbacks.
- **Client** (`src/pft/trainer/client.py`): owns local model/optimizer and client-specific dataloaders.
- **Callbacks** (`src/pft/callbacks/`): algorithm implementations hooked into training events; registered via `algo_factory` in `src/main.py`.
- **Models** (`src/pft/models/`): model factory, PEFT wrappers (LoRA/adapter), and simple backbones; defaults live in `configs/models/`.
- **Datasets** (`src/pft/datasets/`): client-wise data loaders; preprocessing scripts are under `data_preprocessing/` for NumPy and FFCV pipelines.
- **Config** (`configs/`): Hydra configs for defaults, datasets, models, and algorithms; `configs/default.yaml` composes CIFAR-10 + ResNet-18 with no extra callbacks.

## Data & Control Flow

1. **Config load** (`main.py`): Hydra composes configs and validates them.
2. **Initialization**: `CoordTrainer` builds clients, datasets, and callbacks from `recipes.algorithms.callback_list`.
3. **Federated loop**:
   - Select clients → download global weights.
   - Local training loop per client (callbacks wrap optimizer/forward/backward steps).
   - Upload local weights/metrics.
   - Aggregate to update the global model; optional validation.
4. **Personalization phase** (if `fed.mode` is `PFT`/`PFL`): extra local tuning epochs driven by `recipes.personalized_tuning_epochs`.

## Callback System

- **Pattern**: Trainer emits events (`on_fit_start`, `on_comm_round_start`, `on_train_epoch_start`, `on_backward_end`, `on_aggregate_start`, etc.); callbacks respond to modify state, gradients, logging, or aggregation.
- **Composition**: Multiple callbacks can be active; order follows the list in `recipes.algorithms.callback_list`.
- **Example**:
```python
algos = [FedProx(cfg), LocalSuperiorSoup(cfg)]
trainer = CoordTrainer(cfg, algorithms=algos, monitor=None)
trainer.fed_fit()
```

## Configuration Notes

- Key knobs:
  - `fed`: `mode` (`GFL`, `PFT`, `PFL`), `num_clients`, `comm_rounds`, `client_sampling_ratio`
  - `recipes`: `local_epochs`, `personalized_tuning_epochs`, `algorithms.callback_list`
  - `models`: backbone selection, `peft` options, optimizer settings
  - `datasets`: `format` (`numpy`, `beton`, `image`), batch size, workers, paths
- Compose at runtime with Hydra overrides, e.g.:
```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=fedprox \
  fed.num_clients=20 \
  recipes.personalized_tuning_epochs=15
```

## Extension Points

- **Algorithm**: add `src/pft/callbacks/your_algo.py`, register it in `algo_factory`, and create `configs/algorithms/your_algo.yaml`.
- **Model**: extend factories in `src/pft/models/` and add a config in `configs/models/`.
- **Dataset**: add preprocessing under `data_preprocessing/` and a config in `configs/datasets/`; update loaders if the format differs.

## Performance & Practical Tips

- Use FFCV pipelines for faster I/O on large vision datasets.
- Adjust `client_sampling_ratio`, `local_epochs`, and PEFT settings to balance communication vs. accuracy.
- AMP is supported for most callbacks; `scaffold` and `pfedme` are exceptions.
- Keep runs reproducible by setting `recipes.seed` and logging configs with Hydra.

For deeper design background, see inline docstrings and the config files under `configs/`.
