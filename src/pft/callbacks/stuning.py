# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
import os
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from omegaconf import DictConfig

from pft.trainer.client import Client

from loguru import logger
import torch
from torch.cuda.amp import autocast
from copy import deepcopy

class STuning(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        self.model_list = []
        self.masking = True

    def on_fit_start(self, *args, **kwargs) -> None:
        pass

    def on_per_tuning_start(self, *args, **kwargs) -> None:
        pass

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self):
        pass

    def on_download_model_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]

    def on_outer_train_loop_end(self, *args, **kwargs):
        pass

    def on_aggregate_start(self, *args, **kwargs):
        pass

    def on_aggregate_end(self, *args, **kwargs):
        pass

    def on_aggregate_val_end(self, *args, **kwargs):
        pass

    def on_fit_end(self, *args, **kwargs):
        pass

    def on_train_loop_start(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        algo = trainer.cfg.recipes.algorithms.stuning.sparsity_algo
        sparsity_ratio = trainer.cfg.recipes.algorithms.stuning.sparsity_ratio

        client.gen_mask(sparsity_ratio=sparsity_ratio, algo=algo)

    def on_train_epoch_start(self, *args, **kwargs) -> None:
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        pass

    def on_backward_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        if self.masking:
            client.apply_mask()

    def on_optim_step_end(self, *args, **kwargs):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs) -> None:
        pass

    def on_train_val_end(self, *args, **kwargs):
        pass

    def on_train_loop_end(self, *args, **kwargs) -> None:
        pass

    def on_val_loop_start(self, *args, **kwargs):
        pass

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs):
        pass

    def on_val_loop_end(self, *args, **kwargs):
        pass
