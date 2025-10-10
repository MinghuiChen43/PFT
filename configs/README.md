# PFT Configuration Guide

This directory contains configuration files for the PFT framework using Hydra for config management.

## Structure

```
configs/
├── default.yaml           # Main config with defaults
├── datasets/              # Dataset-specific configs
│   └── cifar10.yaml      # Example: CIFAR-10 settings
├── models/                # Model-specific configs
│   └── resnet18.yaml     # Example: ResNet-18 settings
└── algorithms/            # Algorithm-specific configs
    ├── fedprox.yaml      # Example: FedProx settings
    └── lpft.yaml         # Example: LPFT settings
```

## Usage

### Basic Usage

Run with default configuration:
```bash
python src/main.py
```

### Override Configurations

Override specific parameters:
```bash
python src/main.py fed.num_clients=5 recipes.local_epochs=10
```

### Use Different Configs

Use a different dataset:
```bash
python src/main.py datasets=cifar10
```

Use a different model:
```bash
python src/main.py models=resnet18
```

Enable an algorithm:
```bash
python src/main.py +algorithms=fedprox
```

### Complex Example

Personalized fine-tuning with FedProx on 10 CIFAR-10 clients:
```bash
python src/main.py \
  datasets=cifar10 \
  models=resnet18 \
  +algorithms=fedprox \
  fed.mode=PFT \
  fed.num_clients=10 \
  recipes.local_epochs=5 \
  recipes.personalized_tuning_epochs=10
```

## Configuration Sections

### `fed`: Federated Learning Settings
- `mode`: Training mode (GFL, PFT, PFL)
- `num_clients`: Number of federated clients
- `comm_rounds`: Communication rounds
- `client_sampling_ratio`: Fraction of clients sampled per round

### `recipes`: Training Recipe
- `local_epochs`: Local training epochs per round
- `personalized_tuning_epochs`: Personalization epochs
- `algorithms.callback_list`: List of algorithm callbacks to enable

### `datasets`: Dataset Configuration
- `name`: Dataset name
- `format`: Data format (numpy, beton, image)
- `batch_size`: Training batch size

### `models`: Model Configuration
- `name`: Model architecture
- `pretrained`: Use pretrained weights
- `optimizer`: Optimizer settings
- `peft`: Parameter-efficient fine-tuning settings

### `monitors`: Logging and Monitoring
- `local_log_dir`: Directory for logs
- `model_saving_dir`: Directory for model checkpoints

## Creating New Configs

To add a new dataset, model, or algorithm:

1. Create a new YAML file in the appropriate directory
2. Follow the structure of existing examples
3. Use Hydra's composition to combine configs

Example new dataset config (`datasets/my_dataset.yaml`):
```yaml
datasets:
  name: "MyDataset"
  format: "numpy"
  root: "./data/my_dataset"
  num_classes: 100
  batch_size: 32
```

## More Information

- [Hydra Documentation](https://hydra.cc/)
- [OmegaConf Documentation](https://omegaconf.readthedocs.io/)
