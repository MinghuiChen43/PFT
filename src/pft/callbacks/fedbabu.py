# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from loguru import logger


class FedBABU(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        pass

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        pass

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

    def on_train_loop_start(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        if trainer.state.train_loop_mode == "federated_learning":
            logger.info("Freezing head layer parameters...")
            for param in client.model.base.parameters():
                param.requires_grad = True
            for param in client.model.head.parameters():
                param.requires_grad = False
        elif trainer.state.train_loop_mode == "personalized_tuning":
            logger.info("Freezing base layer parameters...")
            if hasattr(client.model, "base_vertex"):
                for param in client.model.base_vertex.base.parameters():
                    param.requires_grad = False
                for param in client.model.base_vertex.head.parameters():
                    param.requires_grad = True
            else:
                for param in client.model.base.parameters():
                    param.requires_grad = False
                for param in client.model.head.parameters():
                    param.requires_grad = True
        else:
            return

    def on_train_epoch_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        pass

    def on_backward_end(self, *args, **kwargs):
        pass

    def on_optim_step_end(self, *args, **kwargs):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs):
        pass

    def on_train_val_end(self, *args, **kwargs):
        pass

    def on_train_loop_end(self, *args, **kwargs):
        pass

    def on_val_loop_start(self, *args, **kwargs):
        pass

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs):
        pass

    def on_val_loop_end(self, *args, **kwargs):
        pass
