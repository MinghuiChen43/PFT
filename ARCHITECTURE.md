# PFT Framework Architecture

This document describes the architecture and design principles of the Personalized Fine-Tuning (PFT) framework.

## Table of Contents

- [Overview](#overview)
- [Design Principles](#design-principles)
- [Core Components](#core-components)
- [Data Flow](#data-flow)
- [Callback System](#callback-system)
- [Configuration System](#configuration-system)
- [Extension Points](#extension-points)

## Overview

PFT is designed as a modular, extensible framework for personalized federated learning research. The architecture follows a coordinator-client pattern with an event-driven callback system for algorithm implementations.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Main Entry (main.py)                 │
│  - Configuration loading (Hydra)                            │
│  - Algorithm factory                                        │
│  - Trainer initialization                                    │
└────────────────────┬─────────────────────────────────────────┘
                     │
        ┌────────────▼────────────┐
        │   CoordTrainer          │
        │  (Coordinator)          │
        │  - Orchestrates FL      │
        │  - Manages clients       │
        │  - Handles aggregation   │
        └────────┬────────────────┘
                 │
     ┌───────────┴───────────┐
     │                       │
┌────▼─────┐          ┌──────▼──────┐
│ Client 1  │          │  Client N   │
│ - Model   │   ...    │  - Model    │
│ - Data    │          │  - Data     │
│ - Trainer │          │  - Trainer  │
└───────────┘          └─────────────┘
     │                       │
     └──────────┬────────────┘
                │
     ┌──────────▼──────────┐
     │   Callback System    │
     │  - Algorithm logic   │
     │  - Event handlers    │
     └─────────────────────┘
```

## Design Principles

### 1. Modularity

Each component has a single, well-defined responsibility:
- **Trainer**: Orchestrates the training process
- **Client**: Encapsulates client-specific state and behavior
- **Callbacks**: Implement algorithm-specific logic
- **Models**: Define network architectures
- **Datasets**: Handle data loading and preprocessing

### 2. Extensibility

New algorithms can be added without modifying core code:
- Implement callback interface
- Register in algorithm factory
- Add configuration file

### 3. Composability

Multiple algorithms can be combined:
```python
algorithms = [FedProx(cfg), LocalSoup(cfg), CometLogger(cfg)]
trainer = CoordTrainer(cfg, algorithms=algorithms, monitor=monitor)
```

### 4. Configuration-Driven

All hyperparameters are configured via Hydra:
- Easy to experiment with different settings
- Reproducible experiments
- No hardcoded values

## Core Components

### 1. Coordinator (CoordTrainer)

**Location**: `src/pft/trainer/coord_trainer.py`

**Responsibilities**:
- Initialize clients and distribute data
- Coordinate communication rounds
- Aggregate client models
- Evaluate global model
- Trigger callback events

**Key Methods**:
- `fed_fit()`: Main federated learning loop
- `personalized_tuning()`: Personalization phase
- `train_loop()`: Client local training
- `val_loop()`: Model evaluation
- `aggregate()`: Model aggregation

**State Management**:
```python
class State:
    round: int              # Current communication round
    epoch: int              # Current local epoch
    train_loop_mode: str    # Mode: federated_learning, personalized_tuning
    acc_list: List[float]   # Validation accuracies
    loss: Tensor            # Current batch loss
    outputs: Tensor         # Model outputs
    labels: Tensor          # Ground truth labels
```

### 2. Client

**Location**: `src/pft/trainer/client.py`

**Responsibilities**:
- Maintain local model
- Load and batch client data
- Track training metrics
- Manage local optimization

**Key Attributes**:
```python
class Client:
    idx: int                    # Client identifier
    model: nn.Module            # Local model
    optimizer: Optimizer        # Local optimizer
    train_loader: DataLoader    # Training data
    val_loader: DataLoader      # Validation data
    test_loader: DataLoader     # Test data
    best_model: nn.Module       # Best checkpoint
    current_epoch: int          # Current epoch
    best_local_val_acc: float   # Best validation accuracy
```

### 3. Callback System

**Location**: `src/pft/callbacks/callback_base.py`

**Design**: Event-driven architecture where algorithms subscribe to training events.

**Event Lifecycle**:

```python
# Federated Learning Workflow
on_fit_start()
  for round in comm_rounds:
    on_comm_round_start()
      for client in selected_clients:
        on_download_model_start()
        on_download_model_end()

        on_train_loop_start()
          for epoch in local_epochs:
            on_train_epoch_start()
              for batch in batches:
                on_optim_zero_grad_start()
                on_optim_zero_grad_end()
                # forward pass
                on_backward_start()
                on_backward_end()
                on_optim_step_end()
                on_train_batch_end()
            on_train_epoch_end()
            on_train_val_end()
        on_train_loop_end()

        on_outer_train_loop_end()

      on_aggregate_start()
      on_aggregate_end()
      on_aggregate_val_end()
on_fit_end()
```

**Example Algorithm Implementation**:

```python
class FedProx(Callback):
    """Adds proximal term to prevent client drift."""

    def on_backward_end(self, client, trainer):
        """Add proximal regularization to gradients."""
        global_model = trainer.global_model
        local_model = client.model
        mu = self.cfg.recipes.algorithms.fedprox.mu

        for global_param, local_param in zip(
            global_model.parameters(),
            local_model.parameters()
        ):
            if local_param.requires_grad:
                # Add proximal term: mu * (w_local - w_global)
                local_param.grad.data += mu * (
                    local_param.data - global_param.data
                )
```

### 4. Model Factory

**Location**: `src/pft/models/basic_model.py`

**Responsibilities**:
- Load pre-trained models
- Apply PEFT methods (LoRA, Adapters)
- Split model into base and head
- Configure model for training

**Model Pipeline**:
```
Load Model → Apply PEFT → Split Base/Head → Return Wrapper
   ↓              ↓             ↓                ↓
 Timm/HF      LoRA/Adapter  BaseHeadSplit    Training-ready
```

**Example**:
```python
def get_model_arch(cfg):
    # 1. Load pre-trained model
    model = create_model(cfg.models.name, pretrained=True)

    # 2. Apply PEFT if configured
    if cfg.models.peft.name == "lora":
        model = apply_lora(model, cfg.models.peft.lora.rank)

    # 3. Split base and head
    base = model.features
    head = model.classifier
    model = BaseHeadSplit(base, head)

    return model
```

### 5. Data Loading

**Location**: `src/pft/datasets/client_dataloader.py`

**Supports Multiple Formats**:
- **NumPy**: `.npz` files for small datasets
- **FFCV**: Fast data loading for large-scale experiments
- **PyTorch**: Standard `DataLoader` for flexibility
- **WILDS**: Benchmark datasets with domain shift

**Client-wise Data Partitioning**:
```python
def get_client_loader(cfg, client_idx, type):
    """Load data for specific client.

    Args:
        cfg: Configuration
        client_idx: Client identifier
        type: "train", "val", or "test"

    Returns:
        DataLoader with client's data partition
    """
    if cfg.datasets.format == "numpy":
        data_file = f"{cfg.datasets.root}/{cfg.datasets.name}/train/{client_idx}.npz"
        # Load and return dataloader
    elif cfg.datasets.format == "beton":
        # FFCV fast loading
        # ...
```

## Data Flow

### Training Loop Data Flow

```
┌──────────────┐
│ Coordinator  │
└──────┬───────┘
       │
       │ 1. Download global model
       ▼
┌──────────────┐
│   Client     │
│              │
│ 2. Load data │◄───── DataLoader
│              │
│ 3. Train     │
│   loop       │
└──────┬───────┘
       │
       │ 4. Callbacks triggered
       ▼
┌─────────────────┐
│ Algorithm Logic │
│ (Callbacks)     │
│                 │
│ - FedProx       │
│ - Scaffold      │
│ - etc.          │
└─────────┬───────┘
          │
          │ 5. Modified gradients/model
          ▼
┌──────────────┐
│  Optimizer   │
│  Update      │
└──────┬───────┘
       │
       │ 6. Upload local model
       ▼
┌──────────────┐
│ Aggregation  │
└──────────────┘
```

### Aggregation Flow

```
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│  Client 1   │ │  Client 2   │ │  Client N   │
│  w₁, n₁     │ │  w₂, n₂     │ │  wₙ, nₙ     │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │
       └───────────────┼───────────────┘
                       │
                       ▼
              ┌────────────────┐
              │   Aggregator   │
              │                │
              │  w_global =    │
              │  Σ(nᵢ/N × wᵢ) │
              └────────┬───────┘
                       │
                       ▼
              ┌────────────────┐
              │  Global Model  │
              └────────────────┘
```

## Callback System

### Design Pattern

The callback system implements the **Observer Pattern**:
- Trainer is the **Subject**
- Callbacks are **Observers**
- Events are **Notifications**

### Benefits

1. **Separation of Concerns**: Algorithm logic separate from training logic
2. **Multiple Algorithms**: Compose multiple callbacks
3. **Easy Testing**: Test callbacks independently
4. **Minimal Changes**: Add algorithms without modifying trainer

### Example: Combining Algorithms

```python
# FedProx + Model Soup + Logging
algorithms = [
    FedProx(cfg),           # Proximal regularization
    LocalSoup(cfg),         # Model averaging
    CometLogger(cfg),       # Experiment tracking
]

trainer = CoordTrainer(cfg, algorithms=algorithms, monitor=monitor)
trainer.fed_fit()

# Execution order:
# 1. FedProx modifies gradients
# 2. LocalSoup manages model checkpoints
# 3. CometLogger logs metrics
```

## Configuration System

### Hydra Composition

```yaml
# configs/default.yaml
defaults:
  - datasets: cifar10      # Compose dataset config
  - models: resnet18       # Compose model config
  - _self_                 # This config has lowest priority

fed:
  mode: PFT
  num_clients: 10

recipes:
  name: fedavg_pft
  algorithms:
    callback_list: []      # Empty by default
```

### Runtime Composition

```bash
# Command line overrides
python src/main.py \
  datasets=domainnet \            # Switch dataset
  models=vit_base \               # Switch model
  +algorithms=fedprox \           # Add algorithm
  fed.num_clients=100 \           # Override parameter
  recipes.algorithms.fedprox.mu=0.01
```

### Configuration Hierarchy

```
Command Line Args (Highest Priority)
        ↓
  Algorithm Config
        ↓
   Model Config
        ↓
  Dataset Config
        ↓
  Default Config (Lowest Priority)
```

## Extension Points

### 1. Adding New Algorithms

**Required Files**:
- `src/pft/callbacks/my_algorithm.py`
- `configs/algorithms/my_algorithm.yaml`

**Steps**:
1. Inherit from `Callback`
2. Override relevant event methods
3. Register in `algo_factory`
4. Create config file

### 2. Adding New Models

**Required Files**:
- `src/pft/models/my_model.py` (if custom architecture)
- `configs/models/my_model.yaml`

**Steps**:
1. Add model to `get_model_arch()` in `basic_model.py`
2. Handle base/head splitting
3. Create config file

### 3. Adding New Datasets

**Required Files**:
- `data_preprocessing/preprocess_my_dataset.py`
- `configs/datasets/my_dataset.yaml`

**Steps**:
1. Create preprocessing script
2. Generate `.npz` or `.beton` files
3. Update `get_client_loader()` if needed
4. Create config file

### 4. Custom Training Loops

Extend `CoordTrainer` for specialized training:

```python
class CustomTrainer(CoordTrainer):
    def custom_training_phase(self):
        """Implement custom training logic."""
        for client in self.clients:
            # Custom logic here
            pass
```

## Performance Considerations

### 1. Data Loading

- **FFCV**: 10-100x faster than PyTorch DataLoader
- **Memory**: Pre-load small datasets to RAM
- **Workers**: Set `num_workers` based on CPU cores

### 2. Model Communication

- **Frequency**: Balance communication rounds vs local epochs
- **Compression**: Consider gradient compression (future work)
- **Partial Updates**: Send only updated parameters (future work)

### 3. Computation

- **AMP**: Use automatic mixed precision for speed
- **Batch Size**: Tune for GPU memory
- **Gradient Accumulation**: For large models

## Testing Strategy

### Unit Tests

Test individual components in isolation:
- Callbacks: Mock trainer and client
- Models: Test forward/backward passes
- Data loaders: Test data shapes and batching

### Integration Tests

Test component interactions:
- Full training loop with minimal data
- Algorithm combinations
- Config loading and validation

### End-to-End Tests

Test complete workflows:
- Full federated learning run
- Personalization workflow
- Result reproducibility

## Future Architecture Improvements

### Planned

- [ ] **Distributed Training**: Multi-GPU and multi-node support
- [ ] **Asynchronous FL**: Remove synchronization barriers
- [ ] **Model Compression**: Quantization and pruning support
- [ ] **Privacy**: Differential privacy integration
- [ ] **Simulation**: Better client simulation for research

### Under Consideration

- [ ] **Plugin System**: Dynamic algorithm loading
- [ ] **Web Interface**: Browser-based experiment management
- [ ] **Auto-tuning**: Hyperparameter optimization
- [ ] **Federated Analytics**: Beyond model training

## References

- [Federated Learning Survey](https://arxiv.org/abs/1912.04977)
- [Personalized FL Survey](https://arxiv.org/abs/2003.08673)
- [PEFT Methods](https://arxiv.org/abs/2110.04366)

---

For implementation details, see the source code documentation and inline comments.
