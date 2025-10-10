# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any

import numpy as np
import tqdm
from pft.callbacks.callback_base import Callback
from torch.cuda.amp import autocast

from copy import deepcopy
from pft.utils.fedoptimizer import PerturbedGradientDescent


class Ditto(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.model_per = deepcopy(client.model)
            client.optimizer_per = PerturbedGradientDescent(
                client.model_per.parameters(),
                lr=trainer.cfg.recipes.optim.lr,
                mu=trainer.cfg.recipes.algorithms.ditto.mu,
            )

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        trainloader = client.train_loader

        client.model_per.train()

        local_epochs = trainer.cfg.recipes.algorithms.ditto.plocal_steps

        client.model_per.to(trainer.device)
        for step in range(local_epochs):
            if trainer.cfg.datasets.format == "beton":
                it = iter(trainloader)
            else:
                it = trainloader

            for batch in it:
                client.optimizer_per.zero_grad()

                inputs, labels = batch

                # Note: using ffcv dataloader, no need to explicitly move to device
                if trainer.cfg.datasets.format != "ffcv":
                    inputs, labels = inputs.to(trainer.device), labels.to(
                        trainer.device
                    )

                if trainer.amp:
                    with autocast():
                        output = client.model_per(inputs)
                        loss = trainer.loss_fn(output, labels)

                    loss.backward()
                    client.optimizer_per.step(client.model.parameters(), trainer.device)
                else:
                    output = client.model_per(inputs)
                    loss = trainer.loss_fn(output, labels)
                    client.optimizer_per.step(client.model.parameters(), trainer.device)
        client.model_per.to("cpu")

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
        pass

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

    def on_per_tuning_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.model_per = deepcopy(client.model)
            client.optimizer_per = PerturbedGradientDescent(
                client.model_per.parameters(),
                lr=trainer.cfg.recipes.optim.lr,
                mu=trainer.cfg.recipes.algorithms.ditto.mu,
            )
