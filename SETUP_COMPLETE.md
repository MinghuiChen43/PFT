# PFT Setup Snapshot ✅

Quick snapshot of the current repository state for the Personalized Fine-Tuning (PFT) framework.

## What’s Ready

- **Package layout**: `src/pft/` with callbacks, datasets, models, trainer, and utils; imports use the `pft` namespace.
- **Hydra configs**: `configs/default.yaml` composes CIFAR-10 + ResNet-18; dataset/model/algorithm configs live under `configs/`.
- **Algorithms available**: callbacks for FedProx, FedRep, FedBABU, Ditto, APFL, FedDyn, FedCBT, FedST, FedSelect, FedSoup, LocalSuperiorSoup, FedNova, Scaffold, MOON, pFedMe, PGFed, FedBN, FedRod, EWC, LPFT, BTFT, and more in `src/pft/callbacks/`.
- **Data prep scripts**: NumPy and FFCV pipelines under `data_preprocessing/` for common vision and text datasets (CIFAR variants, DomainNet, Digit-5, CheXpert, etc.).
- **Tooling**: `pyproject.toml` plus `.flake8` and `.pre-commit-config.yaml` configure black, isort, flake8, mypy; pre-commit is optional but ready.
- **Config validation**: `pft.utils.config_validator.validate_and_raise` runs at startup to catch misconfigured runs early.

## Paths to Know

- `src/main.py` — entry point; wires Hydra config, `algo_factory`, and `CoordTrainer`.
- `configs/` — Hydra configs (`default.yaml`, dataset/model/algorithm variants).
- `src/pft/callbacks/` — algorithm implementations.
- `src/pft/trainer/` — coordinator and client logic.
- `data_preprocessing/` — dataset conversion scripts (NumPy and FFCV).

## Quick Verification

```bash
# Show Hydra help and available overrides
python src/main.py --help

# Dry-run config validation (prints resolved config)
python src/main.py datasets=cifar10 models=resnet18 +algorithms=[] --cfg job
```

## Suggested Next Steps

- Add a `tests/` directory with unit/integration coverage for trainer, callbacks, and loaders.
- Expand configs for additional datasets/models that you plan to use.
- Create runnable examples or notebooks under `examples/` once experiments are ready to publish.

Status: repository is structured and ready for experimentation and extension. 🚀
