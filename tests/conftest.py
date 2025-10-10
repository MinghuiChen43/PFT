"""Pytest configuration and shared fixtures.

This file contains fixtures that are available to all test modules.
"""

import pytest
import torch
from omegaconf import OmegaConf, DictConfig
from typing import Dict, Any


@pytest.fixture
def mock_config() -> DictConfig:
    """Provide a minimal mock configuration for testing.

    Returns:
        DictConfig with basic settings for testing
    """
    config_dict = {
        "fed": {
            "mode": "PFT",
            "num_clients": 5,
            "comm_rounds": 10,
            "client_sampling_ratio": 1.0,
        },
        "recipes": {
            "name": "test_recipe",
            "seed": 42,
            "local_epochs": 2,
            "personalized_tuning_epochs": 5,
            "base_fed_algo": "fedavg",
            "loss_fn": "cross_entropy",
            "label_smoothing": 0.0,
            "algorithms": {
                "callback_list": [],
            },
            "dp": {
                "enabled": False,
            },
        },
        "datasets": {
            "name": "CIFAR10",
            "format": "numpy",
            "root": "./data",
            "num_classes": 10,
            "input_size": [32, 32],
            "batch_size": 32,
            "num_workers": 0,
            "specify_mean_std": True,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "models": {
            "name": "resnet18",
            "pretrained": False,
            "num_classes": 10,
            "device": "cpu",
            "amp": False,
            "optimizer": {
                "name": "sgd",
                "lr": 0.01,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
            "lr_scheduler": {
                "name": "cosine",
                "warmup_epochs": 0,
            },
        },
        "monitors": {
            "name": "default",
            "local_log_dir": "./test_logs",
            "model_saving_dir": "./test_checkpoints",
            "local_val_frequency": 1,
            "checkpoint_frequency": 10,
            "track_feat_diff": False,
        },
    }
    return OmegaConf.create(config_dict)


@pytest.fixture
def mock_model():
    """Provide a simple mock model for testing.

    Returns:
        Simple PyTorch model
    """
    class SimpleModel(torch.nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.fc = torch.nn.Linear(784, num_classes)
            self.base = self.fc  # For compatibility
            self.head = torch.nn.Identity()

        def forward(self, x):
            x = x.view(x.size(0), -1)
            return self.fc(x)

    return SimpleModel()


@pytest.fixture
def mock_data():
    """Provide mock data for testing.

    Returns:
        Tuple of (data, labels)
    """
    data = torch.randn(16, 1, 28, 28)
    labels = torch.randint(0, 10, (16,))
    return data, labels


@pytest.fixture
def mock_dataloader(mock_data):
    """Provide a mock DataLoader for testing.

    Returns:
        DataLoader with mock data
    """
    data, labels = mock_data
    dataset = torch.utils.data.TensorDataset(data, labels)
    return torch.utils.data.DataLoader(dataset, batch_size=4)


@pytest.fixture(autouse=True)
def reset_random_seed():
    """Reset random seeds before each test for reproducibility."""
    torch.manual_seed(42)
    import numpy as np
    np.random.seed(42)
    import random
    random.seed(42)


@pytest.fixture
def temp_dir(tmp_path):
    """Provide a temporary directory for test file operations.

    Args:
        tmp_path: Pytest's tmp_path fixture

    Returns:
        Path to temporary directory
    """
    return tmp_path


def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "integration: mark test as an integration test")
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "gpu: mark test as requiring GPU")
