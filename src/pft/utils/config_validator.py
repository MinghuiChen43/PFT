"""Configuration validation utilities.

This module provides functions to validate configuration files and catch
common configuration errors early.
"""

from omegaconf import DictConfig
from typing import List, Tuple
from loguru import logger


class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""

    pass


def validate_config(cfg: DictConfig) -> Tuple[bool, List[str]]:
    """Validate PFT configuration.

    Args:
        cfg: Configuration object to validate

    Returns:
        Tuple of (is_valid, error_messages)

    Raises:
        ConfigValidationError: If critical validation errors are found
    """
    errors = []
    warnings = []

    # Validate federated learning settings
    errors.extend(_validate_fed_settings(cfg))

    # Validate dataset settings
    errors.extend(_validate_dataset_settings(cfg))

    # Validate model settings
    errors.extend(_validate_model_settings(cfg))

    # Validate recipe settings
    errors.extend(_validate_recipe_settings(cfg))

    # Validate monitor settings
    errors.extend(_validate_monitor_settings(cfg))

    # Log warnings
    for warning in warnings:
        logger.warning(f"Config warning: {warning}")

    # Check for critical errors
    if errors:
        error_msg = "\n".join([f"  - {e}" for e in errors])
        logger.error(f"Configuration validation failed:\n{error_msg}")
        return False, errors

    logger.info("Configuration validation passed ✓")
    return True, []


def _validate_fed_settings(cfg: DictConfig) -> List[str]:
    """Validate federated learning settings."""
    errors = []

    if not hasattr(cfg, "fed"):
        errors.append("Missing 'fed' configuration section")
        return errors

    # Check required fields
    if not hasattr(cfg.fed, "mode"):
        errors.append("Missing 'fed.mode' (should be GFL, PFT, or PFL)")
    elif cfg.fed.mode not in ["GFL", "PFT", "PFL"]:
        errors.append(f"Invalid fed.mode: {cfg.fed.mode}. Must be GFL, PFT, or PFL")

    if not hasattr(cfg.fed, "num_clients"):
        errors.append("Missing 'fed.num_clients'")
    elif cfg.fed.num_clients < 1:
        errors.append(f"fed.num_clients must be >= 1, got {cfg.fed.num_clients}")

    if not hasattr(cfg.fed, "comm_rounds"):
        errors.append("Missing 'fed.comm_rounds'")
    elif cfg.fed.comm_rounds < 1:
        errors.append(f"fed.comm_rounds must be >= 1, got {cfg.fed.comm_rounds}")

    if hasattr(cfg.fed, "client_sampling_ratio"):
        if not (0.0 < cfg.fed.client_sampling_ratio <= 1.0):
            errors.append(
                f"fed.client_sampling_ratio must be in (0, 1], got {cfg.fed.client_sampling_ratio}"
            )

    return errors


def _validate_dataset_settings(cfg: DictConfig) -> List[str]:
    """Validate dataset settings."""
    errors = []

    if not hasattr(cfg, "datasets"):
        errors.append("Missing 'datasets' configuration section")
        return errors

    # Check required fields
    if not hasattr(cfg.datasets, "name"):
        errors.append("Missing 'datasets.name'")

    if not hasattr(cfg.datasets, "format"):
        errors.append("Missing 'datasets.format'")
    elif cfg.datasets.format not in ["numpy", "beton", "image"]:
        errors.append(
            f"Invalid datasets.format: {cfg.datasets.format}. Must be numpy, beton, or image"
        )

    if not hasattr(cfg.datasets, "batch_size"):
        errors.append("Missing 'datasets.batch_size'")
    elif cfg.datasets.batch_size < 1:
        errors.append(f"datasets.batch_size must be >= 1, got {cfg.datasets.batch_size}")

    if not hasattr(cfg.datasets, "num_classes"):
        errors.append("Missing 'datasets.num_classes'")
    elif cfg.datasets.num_classes < 2:
        errors.append(f"datasets.num_classes must be >= 2, got {cfg.datasets.num_classes}")

    return errors


def _validate_model_settings(cfg: DictConfig) -> List[str]:
    """Validate model settings."""
    errors = []

    if not hasattr(cfg, "models"):
        errors.append("Missing 'models' configuration section")
        return errors

    # Check required fields
    if not hasattr(cfg.models, "name"):
        errors.append("Missing 'models.name'")

    if not hasattr(cfg.models, "num_classes"):
        errors.append("Missing 'models.num_classes'")
    elif cfg.models.num_classes != cfg.datasets.num_classes:
        errors.append(
            f"models.num_classes ({cfg.models.num_classes}) != "
            f"datasets.num_classes ({cfg.datasets.num_classes})"
        )

    if not hasattr(cfg.models, "device"):
        errors.append("Missing 'models.device'")
    elif cfg.models.device not in ["cpu", "cuda", "mps"]:
        errors.append(f"Invalid models.device: {cfg.models.device}")

    # Validate optimizer settings
    if hasattr(cfg.models, "optimizer"):
        if not hasattr(cfg.models.optimizer, "lr"):
            errors.append("Missing 'models.optimizer.lr'")
        elif cfg.models.optimizer.lr <= 0:
            errors.append(f"models.optimizer.lr must be > 0, got {cfg.models.optimizer.lr}")

    # Validate PEFT settings if present
    if hasattr(cfg.models, "peft"):
        if hasattr(cfg.models.peft, "name"):
            if cfg.models.peft.name not in ["lora", "adapter"]:
                errors.append(
                    f"Invalid models.peft.name: {cfg.models.peft.name}. Must be lora or adapter"
                )

            if cfg.models.peft.name == "lora":
                if not hasattr(cfg.models.peft, "lora"):
                    errors.append("Missing 'models.peft.lora' configuration")
                elif not hasattr(cfg.models.peft.lora, "rank"):
                    errors.append("Missing 'models.peft.lora.rank'")

    return errors


def _validate_recipe_settings(cfg: DictConfig) -> List[str]:
    """Validate recipe settings."""
    errors = []

    if not hasattr(cfg, "recipes"):
        errors.append("Missing 'recipes' configuration section")
        return errors

    # Check required fields
    if not hasattr(cfg.recipes, "local_epochs"):
        errors.append("Missing 'recipes.local_epochs'")
    elif cfg.recipes.local_epochs < 1:
        errors.append(f"recipes.local_epochs must be >= 1, got {cfg.recipes.local_epochs}")

    # Validate personalization settings for PFT/PFL modes
    if cfg.fed.mode in ["PFT", "PFL"]:
        if not hasattr(cfg.recipes, "personalized_tuning_epochs"):
            errors.append("Missing 'recipes.personalized_tuning_epochs' for PFT/PFL mode")
        elif cfg.recipes.personalized_tuning_epochs < 1:
            errors.append(
                f"recipes.personalized_tuning_epochs must be >= 1, "
                f"got {cfg.recipes.personalized_tuning_epochs}"
            )

        if not hasattr(cfg.recipes, "base_fed_algo"):
            errors.append("Missing 'recipes.base_fed_algo' for PFT/PFL mode")

    # Validate algorithm settings
    if hasattr(cfg.recipes, "algorithms"):
        if not hasattr(cfg.recipes.algorithms, "callback_list"):
            errors.append("Missing 'recipes.algorithms.callback_list'")
        elif not isinstance(cfg.recipes.algorithms.callback_list, list):
            errors.append("recipes.algorithms.callback_list must be a list")

    return errors


def _validate_monitor_settings(cfg: DictConfig) -> List[str]:
    """Validate monitoring settings."""
    errors = []

    if not hasattr(cfg, "monitors"):
        errors.append("Missing 'monitors' configuration section")
        return errors

    # Check required fields
    if not hasattr(cfg.monitors, "local_log_dir"):
        errors.append("Missing 'monitors.local_log_dir'")

    if not hasattr(cfg.monitors, "model_saving_dir"):
        errors.append("Missing 'monitors.model_saving_dir'")

    if hasattr(cfg.monitors, "local_val_frequency"):
        if cfg.monitors.local_val_frequency < 1:
            errors.append(
                f"monitors.local_val_frequency must be >= 1, "
                f"got {cfg.monitors.local_val_frequency}"
            )

    return errors


def validate_and_raise(cfg: DictConfig) -> None:
    """Validate configuration and raise exception if invalid.

    Args:
        cfg: Configuration to validate

    Raises:
        ConfigValidationError: If configuration is invalid
    """
    is_valid, errors = validate_config(cfg)
    if not is_valid:
        raise ConfigValidationError(f"Invalid configuration:\n" + "\n".join(errors))
