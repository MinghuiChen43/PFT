# PFT: Personalized Fine-Tuning Framework

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

PFT is a research-friendly framework for **personalized fine-tuning** in federated learning settings. It lets you adapt foundation models to heterogeneous client data while retaining a simple, Hydra-driven workflow.

## Quick Links
- [Installation](#installation)
- [Run an Experiment](#run-an-experiment)
- [Project Layout](#project-layout)
- [Algorithms & Strategies](#algorithms--strategies)
- [Datasets & Models](#datasets--models)
- [Configuration Basics](#configuration-basics)
- [Data Preparation](#data-preparation)
- [Development](#development)
- [Citation](#citation)

## Highlights

✨ **Personalized FL focus**: Fine-tune pre-trained models per client with PEFT (LoRA, adapters), linear probing, or full fine-tuning.  
🔬 **Broad algorithm coverage**: 20+ federated and personalization methods (FedAvg, FedProx, Scaffold, MOON, Ditto, FedRep, FedBABU, APFL, FedSoup, LocalSuperiorSoup, and more).  
🎛️ **Configuration-first**: Hydra configs for datasets, models, and algorithms; composable callback system for rapid experimentation.  
📦 **Flexible data/model support**: Works with NumPy, PyTorch dataloaders, and FFCV pipelines; supports ResNet, ViT/CLIP, and custom architectures.  
🛠️ **Practical utilities**: Logging, checkpoints, and type hints out of the box, with optional dev tooling (black, isort, flake8, mypy, pre-commit).

## Installation

```bash
# Clone the repository
git clone https://github.com/MinghuiChen43/PFT.git
cd PFT

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Install development dependencies and hooks
pip install -r requirements-dev.txt
pre-commit install
```

## Run an Experiment

Hydra overrides make experiments easy:

```bash
# Personalized fine-tuning on CIFAR-10
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  fed.mode=PFT \
  fed.num_clients=10 \
  recipes.personalized_tuning_epochs=10

# FedProx-enabled run
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=fedprox \
  fed.mode=PFT

# LoRA parameter-efficient tuning
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  models.peft.name=lora \
  models.peft.lora.rank=8 \
  fed.mode=PFT
```

## Project Layout

```
PFT/
├── configs/              # Hydra configs (default, datasets, models, algorithms)
├── data_preprocessing/   # Scripts for NumPy/FFCV dataset preparation
├── src/
│   ├── main.py           # Entry point with algorithm factory
│   ├── pft/              # Core framework (callbacks, datasets, models, trainer, utils)
│   └── utils/            # Shared utilities
├── ARCHITECTURE.md       # Deeper dive into design
├── requirements*.txt     # Runtime and dev dependencies
└── README.md
```

## Algorithms & Strategies

- **Federated baselines**: FedAvg, FedProx, Scaffold, MOON, FedNova, FedDyn, FedCBT, FedST, FedSelect, pFedMe, PGFed
- **Personalization**: FedRep, FedBABU, Ditto, Per-FedAvg, APFL, FedBN
- **Model soup & ensembles**: FedSoup, LocalSuperiorSoup
- **Fine-tuning strategies**: LPFT (linear probing), BTFT (batch-norm top layers), full fine-tuning
- **Regularization & distillation**: FedRod, EWC, FedFomo

## Datasets & Models

- **Datasets**: CIFAR-10/100, Tiny-ImageNet, ImageNet, DomainNet, Digit-5, MNIST/Fashion-MNIST, CIFAR-10-C/100-C, Tiny-ImageNet-C, Camelyon17, CheXpert, Shakespeare, AG News, Amazon Review, and more (see `data_preprocessing/` for scripts).
- **Models**: ResNet (18/34/50), VGG, DenseNet, ViT/CLIP, DigitModel, LSTM, SimpleViT, plus timm and Hugging Face backbones (default config ships with `resnet18` on CIFAR-10).

## Configuration Basics

- Training mode via `fed.mode`: `GFL` (general FL), `PFT` (personalized fine-tuning), or `PFL` (collaborative + personalization).  
- Key knobs:
  - `fed`: `num_clients`, `comm_rounds`, `client_sampling_ratio`
  - `recipes`: `local_epochs`, `personalized_tuning_epochs`, `algorithms.callback_list`
  - `models`: `pretrained`, `peft` (e.g., LoRA), `optimizer`
  - `datasets`: `format` (`numpy`, `beton`, `image`), `batch_size`, `num_workers`
- See `configs/README.md` for deeper configuration guidance.

## Data Preparation

Utilities for building client-wise datasets live in `data_preprocessing/`:
- `numpy_dataloader/`: scripts to generate NumPy-based datasets and splits.
- `ffcv_dataloader/`: converters for FFCV pipelines (e.g., CIFAR variants, DomainNet, CheXpert).
Adjust paths inside the scripts to point to your raw data before running them.

## Development

Quality checks (optional but recommended):

```bash
black src/
isort src/
flake8 src/
mypy src/
pre-commit run --all-files
```

If you add tests, run them with `pytest` (optionally with coverage: `pytest --cov=src/pft --cov-report=html`).

## Citation

If you use PFT in your research, please cite the accompanying paper:

```bibtex
@article{chen2025closer,
  title={A Closer Look at Personalized Fine-Tuning in Heterogeneous Federated Learning},
  author={Chen, Minghui and Ghoukasian, Hrad and Jin, Ruinan and Wang, Zehua and Karimireddy, Sai Praneeth and Li, Xiaoxiao},
  journal={arXiv preprint arXiv:2511.12695},
  year={2025}
}
```

## License

This project is licensed under the MIT License; see the `LICENSE` file for details.

## Contributing

Contributions are welcome—see `CONTRIBUTING.md` for guidelines.
