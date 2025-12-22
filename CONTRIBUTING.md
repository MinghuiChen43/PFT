# Contributing to PFT

Thanks for helping improve PFT! This guide keeps contributions consistent and easy to review.

## Quick Links
- [Local Setup](#local-setup)
- [Workflow](#workflow)
- [Style & Quality](#style--quality)
- [Tests](#tests)
- [Documentation Updates](#documentation-updates)
- [Adding Features](#adding-features)
- [Pull Request Checklist](#pull-request-checklist)

## Local Setup

```bash
git clone https://github.com/MinghuiChen43/PFT.git
cd PFT
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional, recommended for contributions
pre-commit install                  # optional hooks
```

## Workflow

- Create a feature branch from `main`: `git checkout -b feature/my-change` (or `fix/…`, `docs/…`).
- Keep your branch in sync: `git fetch origin && git rebase origin/main`.
- Make focused commits with clear messages (e.g., `feat: add fedprox config validation`).
- Open a PR against `main` with a short summary and testing notes.

## Style & Quality

- **Formatting**: `black src/` and `isort src/`.
- **Linting**: `flake8 src/`.
- **Typing**: `mypy src/` (where annotations exist).
- **Hooks**: `pre-commit run --all-files` before pushing.
- Add small, purposeful comments only where logic is non-obvious.

## Tests

- Add tests alongside new code under `tests/` (create the directory if needed).
- Prefer `pytest` fixtures for shared setup.
- Useful commands:
  - `pytest` (all tests)
  - `pytest --cov=src/pft --cov-report=html` (coverage)
  - `pytest path/to/test_file.py::TestClass::test_case` (specific test)

## Documentation Updates

- Update `README.md`, `ARCHITECTURE.md`, or config docs when behavior or configuration changes.
- Keep examples runnable; align commands with existing configs.
- Mention new algorithms, datasets, or models where relevant.

## Adding Features

- **Algorithm**: add a callback in `src/pft/callbacks/`, register it in `algo_factory` (`src/main.py`), and add a config under `configs/algorithms/`.
- **Model**: extend factories in `src/pft/models/` and add a config in `configs/models/`.
- **Dataset**: add preprocessing scripts under `data_preprocessing/` and a config in `configs/datasets/`; update loaders if a new format is introduced.
- **Configuration validation**: if new settings are added, extend the validator to surface clear errors early.

## Pull Request Checklist

- [ ] Code formatted and imports sorted (`black`, `isort`)
- [ ] Linting and typing checks run (`flake8`, `mypy` where applicable)
- [ ] Tests added/updated and executed (`pytest`)
- [ ] Docs/examples updated if behavior or configs changed
- [ ] PR description includes what changed and how it was tested

We appreciate your time and contributions—thank you! 🎉
