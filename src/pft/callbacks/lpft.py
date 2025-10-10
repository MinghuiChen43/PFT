# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from loguru import logger


class LPFT(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        pass

    def on_per_tuning_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        trainer.personalized_tuning_epochs = trainer.personalized_tuning_epochs // 2
        if trainer.cfg.recipes.algorithms.lpft.no_lp:
            trainer.skip_init_per_tuning = True
        else:
            for client in trainer.clients:
                for param in client.model.base.parameters():
                    param.requires_grad = False

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        pass

    def on_outer_train_loop_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        if not trainer.cfg.recipes.algorithms.lpft.no_ft:
            # unfreezing all layers
            for param in client.model.base.parameters():
                param.requires_grad = True

            if trainer.state.train_loop_mode == "personalized_tuning":
                local_epochs = trainer.personalized_tuning_epochs + 1
            else:
                local_epochs = trainer.local_epochs
            trainer.train_loop(
                client=client,
                local_epochs=local_epochs,
            )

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
        if trainer.state.train_loop_mode != "personalized_tuning":
            if trainer.cfg.recipes.algorithms.lpft.no_lp:
                trainer.skip_init_per_tuning = True
            else:
                for client in trainer.clients:
                    for param in client.model.base.parameters():
                        param.requires_grad = False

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
