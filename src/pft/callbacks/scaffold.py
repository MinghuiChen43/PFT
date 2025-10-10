# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import tqdm
from pft.callbacks.callback_base import Callback
from torch.cuda.amp import autocast
from torch.optim import SGD


"""
FedTrainer Event Framework
def fed_fit():
    # on_fit_start
    for round in comm_rounds:
        # on_comm_round_start
        for client in clients:
            # on_download_model_start
            download_model()
            # on_download_model_end

            train_loop(client)
        
        # on_aggregate_start
        aggregate()
        # on_aggregate_end

        val_loop()
        # on_aggregate_val_end()

    # on_fit_end

def train_loop:
    # on_train_loop_start
    for epoch in epochs:
        # on_train_epoch_start
        for batch in batches:
            # on_optim_zero_grad_start
            optmizer.zero_grad()
            # on_optim_zero_grad_end

            forward()

            # on_backward_start
            backward()
            # on_backward_end

            optimizer.step()
            # on_optim_step_end

            lr_scheduler.step()
            # on_train_batch_end
        # on_train_epoch_end

        val_loop()
        # on_train_val_end()

    # on_train_loop_end

def val_loop:
    # on_val_loop_start
    for batch in batches:
        # on_forward_start
        forward()
        # on_forward_end
    # on_val_loop_end

"""


class Scaffold(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        trainer.global_c = []
        for param in trainer.global_model.parameters():
            trainer.global_c.append(torch.zeros_like(param))

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        client.global_model = trainer.global_model
        client.global_c = trainer.global_c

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
        if trainer.state.train_loop_mode == "personalized_tuning":
            client.optimizer = SGD(
                client.model.parameters(), lr=trainer.cfg.recipes.optim.lr
            )

    def on_train_epoch_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        pass

    def on_backward_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        client.global_c.to(trainer.device)
        client.client_c.to(trainer.device)
        if trainer.state.train_loop_mode == "federated_learning":
            client.optimizer.step(client.global_c, client.client_c)
        client.skip_optimizer_step_flag = True
        client.global_c.to("cpu")
        client.client_c.to("cpu")

    def on_optim_step_end(self, *args, **kwargs):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        num_batches = len(client.train_loader)

        for ci, c, x, yi in zip(
            client.client_c,
            client.global_c,
            client.global_model.parameters(),
            client.model.parameters(),
        ):
            ci.data = (
                ci
                - c
                + 1 / num_batches / client.optimizer.param_groups[0]["lr"] * (x - yi)
            )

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
