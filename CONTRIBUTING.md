# Contributing to PFT

Thank you for your interest in contributing to the Personalized Fine-Tuning (PFT) Framework! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Code Style](#code-style)
- [Testing](#testing)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Adding New Features](#adding-new-features)

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors. We expect:

- **Respect**: Treat everyone with respect and consideration
- **Collaboration**: Work together constructively
- **Openness**: Be open to feedback and different perspectives
- **Professionalism**: Maintain professional conduct in all interactions

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Familiarity with PyTorch and federated learning concepts

### Fork and Clone

1. Fork the repository on GitHub
2. Clone your fork locally:

```bash
git clone https://github.com/YOUR-USERNAME/PFT.git
cd PFT
```

3. Add the upstream repository:

```bash
git remote add upstream https://github.com/original-org/PFT.git
```

### Set Up Development Environment

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

## Development Workflow

### 1. Create a Branch

Always create a new branch for your work:

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

Branch naming conventions:
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation changes
- `refactor/` - Code refactoring
- `test/` - Test additions or modifications

### 2. Make Changes

- Write clear, concise code
- Follow the code style guidelines (see below)
- Add tests for new functionality
- Update documentation as needed

### 3. Commit Your Changes

```bash
git add .
git commit -m "feat: add new personalization algorithm"
```

**Commit Message Format:**

```
<type>: <subject>

<body (optional)>

<footer (optional)>
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

Example:
```
feat: add LoRA support for personalized fine-tuning

- Implement LoRA wrapper for vision transformers
- Add configuration options for rank and alpha
- Update documentation with LoRA examples

Closes #123
```

### 4. Sync with Upstream

Keep your branch up to date:

```bash
git fetch upstream
git rebase upstream/main
```

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub.

## Code Style

### Python Style Guide

We follow PEP 8 with some modifications:

- **Line length**: 100 characters (enforced by Black)
- **Imports**: Sorted with isort
- **Type hints**: Required for all public functions
- **Docstrings**: Google style for all public classes and functions

### Automated Formatting

Run before committing:

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint
flake8 src/ tests/

# Type check
mypy src/
```

Or run all checks:

```bash
pre-commit run --all-files
```

### Example Code

```python
from typing import Dict, List, Optional

from pft.callbacks.callback_base import Callback


class MyAlgorithm(Callback):
    """Implementation of My Algorithm for personalized federated learning.

    This algorithm does XYZ to improve personalization...

    Args:
        cfg: Configuration object containing hyperparameters
        param1: Description of param1
        param2: Description of param2

    Attributes:
        state: Current state of the algorithm
        metrics: Collected metrics

    Example:
        >>> algo = MyAlgorithm(cfg, param1=0.1)
        >>> algo.on_train_loop_start(trainer, client)
    """

    def __init__(self, cfg: DictConfig, param1: float = 0.1) -> None:
        super().__init__()
        self.cfg = cfg
        self.param1 = param1
        self.state: Dict[str, Any] = {}

    def on_train_loop_start(self, trainer: Any, client: Any) -> None:
        """Called at the start of training loop.

        Args:
            trainer: The federated trainer instance
            client: The current client being trained
        """
        # Implementation here
        pass
```

## Testing

### Writing Tests

- Place tests in `tests/` directory
- Mirror the source code structure
- Use descriptive test names
- Test both success and failure cases
- Use fixtures for common setup

Example test structure:

```python
import pytest
from pft.trainer.client import Client


class TestClient:
    """Tests for the Client class."""

    @pytest.fixture
    def mock_config(self):
        """Provide a mock configuration."""
        return {...}

    @pytest.fixture
    def client(self, mock_config):
        """Create a test client instance."""
        return Client(mock_config, idx=0)

    def test_client_initialization(self, client):
        """Test that client initializes correctly."""
        assert client.idx == 0
        assert client.model is not None

    def test_client_training(self, client):
        """Test client local training."""
        # Test implementation
        pass
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/pft --cov-report=html

# Run specific test file
pytest tests/pft/test_trainer.py

# Run specific test
pytest tests/pft/test_trainer.py::TestClient::test_initialization

# Run tests matching pattern
pytest -k "test_client"

# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration
```

### Test Categories

Mark tests with appropriate markers:

```python
@pytest.mark.unit
def test_unit_functionality():
    pass

@pytest.mark.integration
def test_integration_workflow():
    pass

@pytest.mark.slow
def test_expensive_operation():
    pass
```

## Documentation

### Docstring Format

Use Google-style docstrings:

```python
def function_name(param1: int, param2: str = "default") -> bool:
    """Short description of function.

    Longer description with more details about what the function does,
    its behavior, and any important notes.

    Args:
        param1: Description of param1
        param2: Description of param2, defaults to "default"

    Returns:
        True if successful, False otherwise

    Raises:
        ValueError: If param1 is negative
        RuntimeError: If operation fails

    Example:
        >>> result = function_name(42, "test")
        >>> print(result)
        True
    """
    pass
```

### Documentation Files

- Update relevant `.md` files when adding features
- Keep README.md up to date with new capabilities
- Add examples to demonstrate new functionality
- Update configuration documentation for new options

## Pull Request Process

### Before Submitting

- [ ] Tests pass locally: `pytest`
- [ ] Code is formatted: `black` and `isort`
- [ ] Linting passes: `flake8`
- [ ] Type checking passes: `mypy`
- [ ] Documentation is updated
- [ ] CHANGELOG.md is updated (if applicable)
- [ ] Commit messages follow the format

### PR Description Template

```markdown
## Description
Brief description of what this PR does

## Type of Change
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## How Has This Been Tested?
Describe the tests you ran to verify your changes

## Checklist
- [ ] My code follows the style guidelines
- [ ] I have performed a self-review
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] I have made corresponding changes to the documentation
- [ ] My changes generate no new warnings
- [ ] I have added tests that prove my fix is effective or that my feature works
- [ ] New and existing unit tests pass locally
- [ ] Any dependent changes have been merged and published

## Screenshots (if applicable)
Add screenshots to help explain your changes

## Additional Notes
Any additional information that reviewers should know
```

### Review Process

1. **Automated Checks**: CI must pass (tests, linting, formatting)
2. **Code Review**: At least one maintainer review required
3. **Testing**: Reviewers may test the changes locally
4. **Discussion**: Address all review comments
5. **Approval**: Once approved, a maintainer will merge

### After Merge

- Delete your branch: `git branch -d feature/your-feature-name`
- Sync your fork: `git pull upstream main`

## Adding New Features

### Adding a New Algorithm

1. **Create the callback file**: `src/pft/callbacks/my_algorithm.py`

```python
from pft.callbacks.callback_base import Callback

class MyAlgorithm(Callback):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def on_backward_end(self, client, trainer):
        # Your algorithm logic here
        pass
```

2. **Register in main.py**:

```python
from pft.callbacks.my_algorithm import MyAlgorithm

algo_map = {
    # ...
    "my_algorithm": MyAlgorithm,
}
```

3. **Create config file**: `configs/algorithms/my_algorithm.yaml`

```yaml
recipes:
  algorithms:
    callback_list: ["my_algorithm"]
    my_algorithm:
      param1: 0.1
      param2: "value"
```

4. **Add tests**: `tests/pft/callbacks/test_my_algorithm.py`

5. **Update documentation**: Add to README.md's algorithm list

### Adding a New Dataset

1. Create preprocessing script in `data_preprocessing/`
2. Update `client_dataloader.py` if needed
3. Create dataset config in `configs/datasets/`
4. Add tests
5. Update documentation

### Adding a New Model

1. Add model to `src/pft/models/`
2. Update `get_model_arch()` in `basic_model.py`
3. Create model config in `configs/models/`
4. Add tests
5. Update documentation

## Questions?

- Open an issue for questions
- Join discussions on GitHub Discussions
- Check existing issues and PRs for similar topics

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to PFT! 🎉
