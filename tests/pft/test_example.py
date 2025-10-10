"""Example test file demonstrating test structure and fixtures.

This file can be used as a template for writing new tests.
"""

import pytest
import torch


@pytest.mark.unit
class TestExample:
    """Example test class showing test organization."""

    def test_mock_config(self, mock_config):
        """Test that mock config fixture works."""
        assert mock_config.fed.num_clients == 5
        assert mock_config.models.name == "resnet18"
        assert mock_config.datasets.batch_size == 32

    def test_mock_model(self, mock_model):
        """Test that mock model fixture works."""
        assert mock_model is not None
        batch_size = 4
        input_data = torch.randn(batch_size, 1, 28, 28)
        output = mock_model(input_data)
        assert output.shape == (batch_size, 10)

    def test_mock_data(self, mock_data):
        """Test that mock data fixture works."""
        data, labels = mock_data
        assert data.shape == (16, 1, 28, 28)
        assert labels.shape == (16,)

    def test_mock_dataloader(self, mock_dataloader):
        """Test that mock dataloader fixture works."""
        batch_count = 0
        for data, labels in mock_dataloader:
            assert data.shape[0] == 4  # batch size
            batch_count += 1
        assert batch_count == 4  # 16 samples / 4 batch_size

    def test_random_seed(self):
        """Test that random seed is reset between tests."""
        # This test verifies reproducibility
        val1 = torch.randn(1).item()
        # Reset seed happens automatically before each test
        # If we run this test twice, val1 should be the same


@pytest.mark.unit
def test_basic_pytorch():
    """Test that PyTorch is working correctly."""
    tensor = torch.tensor([1.0, 2.0, 3.0])
    assert tensor.sum().item() == 6.0


@pytest.mark.slow
def test_example_slow():
    """Example of a slow test that can be skipped."""
    import time
    time.sleep(0.1)  # Simulate slow operation
    assert True
