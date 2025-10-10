# PFT: Personalized Fine-Tuning Framework

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive framework for **Personalized Fine-Tuning** in federated learning environments. PFT enables researchers and practitioners to train personalized models that adapt to individual client data distributions while leveraging the power of collaborative learning.

## Features

✨ **Personalized Fine-Tuning Focus**
- Fine-tune pre-trained foundation models for individual clients
- Support for Parameter-Efficient Fine-Tuning (PEFT) methods (LoRA, Adapters)
- Linear probing and full fine-tuning strategies

🔬 **Rich Algorithm Support**
- 20+ federated learning algorithms (FedAvg, FedProx, Scaffold, MOON, etc.)
- Personalization methods (Ditto, FedRep, FedBABU, Per-FedAvg, APFL)
- Model soup techniques (FedSoup, LocalSuperiorSoup)

🚀 **Production-Ready**
- Clean, well-documented codebase
- Comprehensive testing framework
- Type hints and linting
- Hydra-based configuration management

🎯 **Flexible & Extensible**
- Modular callback system for easy algorithm implementation
- Support for multiple data formats (NumPy, FFCV, PyTorch)
- Compatible with popular model architectures (ResNet, ViT, CLIP, etc.)

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/PFT.git
cd PFT

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install -r requirements-dev.txt

# Install pre-commit hooks (optional, for development)
pre-commit install
```

### Basic Usage

Run personalized fine-tuning on CIFAR-10:

```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  fed.mode=PFT \
  fed.num_clients=10 \
  recipes.personalized_tuning_epochs=10
```

With FedProx algorithm:

```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=fedprox \
  fed.mode=PFT
```

## Architecture

The framework is organized into modular components:

```
PFT/
├── configs/              # Hydra configuration files
│   ├── default.yaml     # Main configuration
│   ├── datasets/        # Dataset configs (CIFAR, ImageNet, etc.)
│   ├── models/          # Model configs (ResNet, ViT, etc.)
│   └── algorithms/      # Algorithm configs (FedProx, LPFT, etc.)
├── src/
│   ├── main.py          # Main entry point
│   └── pft/             # Core framework
│       ├── callbacks/   # Algorithm implementations
│       ├── datasets/    # Data loading utilities
│       ├── models/      # Model architectures
│       ├── trainer/     # Training orchestration
│       └── utils/       # Utility functions
├── tests/               # Unit and integration tests
├── examples/            # Example scripts and notebooks
└── data_preprocessing/  # Data preparation scripts
```

## Supported Algorithms

### Federated Learning Baselines
- **FedAvg**: Federated Averaging
- **FedProx**: Proximal regularization for heterogeneous data
- **Scaffold**: Variance reduction with control variates
- **MOON**: Model contrastive learning
- **FedNova**: Normalized averaging for heterogeneous local steps

### Personalization Methods
- **FedRep**: Separate representation and head learning
- **FedBABU**: Body and head update separation
- **Ditto**: Personalized federated learning via Moreau envelope
- **Per-FedAvg**: Meta-learning for personalization
- **APFL**: Adaptive personalized federated learning

### Model Soup & Ensemble
- **FedSoup**: Federated model soups
- **LocalSuperiorSoup**: Client-specific model averaging

### Fine-Tuning Strategies
- **LPFT**: Linear probing fine-tuning
- **BTFT**: Batch-normalized top layers fine-tuning
- **Full Fine-Tuning**: End-to-end adaptation

### Others
- **FedBN**: Batch normalization personalization
- **FedRod**: Feature-based knowledge distillation
- **EWC**: Elastic weight consolidation
- **And more...**

## Supported Datasets

- **Vision**: CIFAR-10/100, ImageNet, Tiny-ImageNet, DomainNet
- **Medical**: Camelyon17, CheXpert
- **Corrupted**: CIFAR-10-C, CIFAR-100-C, Tiny-ImageNet-C
- **Text**: Shakespeare, AG News, Amazon Review
- **Other**: Digit-5, MNIST, Fashion-MNIST

## Supported Models

- **CNNs**: ResNet (18/34/50), VGG, DenseNet
- **Transformers**: ViT (Vision Transformer), CLIP
- **Custom**: DigitModel, LSTM, SimpleViT
- **Pre-trained**: Timm models, Hugging Face models

## Configuration Guide

### Training Modes

PFT supports three federated learning modes:

1. **GFL (General Federated Learning)**: Standard collaborative training
2. **PFT (Personalized Fine-Tuning)**: Fine-tune pre-trained global model for each client
3. **PFL (Personalized Federated Learning)**: Collaborative training + personalization

Set via `fed.mode`:

```bash
python src/main.py fed.mode=PFT  # Personalized fine-tuning
```

### Key Configuration Options

**Federated Settings (`fed`):**
- `num_clients`: Number of participating clients
- `comm_rounds`: Number of communication rounds
- `client_sampling_ratio`: Fraction of clients per round

**Training Recipe (`recipes`):**
- `local_epochs`: Local training epochs per round
- `personalized_tuning_epochs`: Personalization phase epochs
- `algorithms.callback_list`: List of enabled algorithms

**Model Configuration (`models`):**
- `pretrained`: Use pre-trained weights
- `peft`: PEFT configuration (LoRA, Adapter)
- `optimizer`: Optimizer settings (SGD, AdamW)

**Dataset Configuration (`datasets`):**
- `format`: Data format (`numpy`, `beton`, `image`)
- `batch_size`: Training batch size
- `num_workers`: DataLoader workers

See [configs/README.md](configs/README.md) for detailed configuration guide.

## Examples

### Example 1: Linear Probing Fine-Tuning

Fine-tune only the classification head:

```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=lpft \
  fed.mode=PFT \
  recipes.personalized_tuning_epochs=20
```

### Example 2: LoRA Fine-Tuning

Use Parameter-Efficient Fine-Tuning with LoRA:

```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  models.peft.name=lora \
  models.peft.lora.rank=8 \
  fed.mode=PFT
```

### Example 3: FedProx + Personalization

Federated learning with FedProx, followed by personalization:

```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=fedprox \
  fed.mode=PFL \
  fed.num_clients=100 \
  fed.comm_rounds=100 \
  recipes.local_epochs=5 \
  recipes.personalized_tuning_epochs=10
```

## Development

### Code Quality

The project uses automated code quality tools:

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/

# Run all checks
pre-commit run --all-files
```

### Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/pft --cov-report=html

# Run specific test file
pytest tests/test_trainer.py

# Run integration tests only
pytest -m integration
```

### Adding New Algorithms

1. Create a new callback in `src/pft/callbacks/your_algorithm.py`
2. Inherit from `Callback` base class
3. Override relevant event handlers
4. Register in `src/main.py` `algo_factory`
5. Create config file in `configs/algorithms/your_algorithm.yaml`

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## Project Structure Details

### Core Components

**`src/pft/trainer/`**
- `coord_trainer.py`: Main coordinator for federated training
- `client.py`: Individual client implementation
- `flwr_client.py` & `flwr_coordinator.py`: Flower framework integration

**`src/pft/callbacks/`**
- Modular algorithm implementations
- Event-driven callback system
- Easy to extend and compose

**`src/pft/models/`**
- Model factory and utilities
- PEFT wrappers (LoRA, Adapter)
- Custom architectures

**`src/pft/datasets/`**
- Multi-format data loading (NumPy, FFCV, PyTorch)
- Client-wise data partitioning
- Dataset statistics calculation

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{pft2024,
  title = {PFT: Personalized Fine-Tuning Framework},
  author = {PFT Team},
  year = {2024},
  url = {https://github.com/your-org/PFT}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built on top of [PyTorch](https://pytorch.org/)
- Configuration management with [Hydra](https://hydra.cc/)
- Fast data loading with [FFCV](https://ffcv.io/)
- Experiment tracking with [Comet ML](https://www.comet.ml/)
- Model library from [Timm](https://github.com/huggingface/pytorch-image-models)

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Support

- **Documentation**: [Full documentation](https://your-docs-url.com)
- **Issues**: [GitHub Issues](https://github.com/your-org/PFT/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/PFT/discussions)

## Roadmap

- [ ] Multi-GPU and distributed training support
- [ ] More PEFT methods (Prefix-tuning, P-tuning)
- [ ] Additional datasets and benchmarks
- [ ] Web interface for experiment management
- [ ] Model compression and quantization
- [ ] Privacy-preserving techniques (Differential Privacy)

---

**Made with ❤️ for federated learning research**
