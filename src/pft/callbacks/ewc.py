# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any

from tqdm import tqdm
from pft.callbacks.callback_base import Callback

from copy import deepcopy
import torch
from torch.cuda.amp import autocast


class EWC(Callback):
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
        pass

    def on_train_epoch_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        if trainer.state.train_loop_mode == "personalized_tuning":
            trainer.state.loss_ewc = self.compute_ewc(client)
            trainer.state.loss += trainer.state.loss_ewc

    def on_backward_end(self, *args, **kwargs):
        pass

    def on_optim_step_end(self, *args, **kwargs):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        alpha = 1
        self.get_fisher_diagonal(trainer, client)
        for n, p in client.fisher_dict.items():
            client.fisher_dict[n][: len(client.fisher_dict[n])] = (
                alpha * client.fisher_dict[n]
                + (1 - alpha) * client.fisher_dict[n][: len(client.fisher_dict[n])]
            )
        client.mean_dict = {
            n: p.clone().detach()
            for n, p in client.model.named_parameters()
            if p.requires_grad
        }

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
            self.get_fisher_diagonal(trainer, client)
            client.mean_dict = {
                n: p.clone().detach()
                for n, p in client.model.named_parameters()
                if p.requires_grad
            }

    def compute_ewc(self, client):
        loss = 0
        for n, p in client.model.named_parameters():
            if n in client.fisher_dict.keys():
                loss += (
                    torch.sum(
                        (client.fisher_dict[n])
                        * (p[: len(client.mean_dict[n])] - client.mean_dict[n]).pow(2)
                    )
                    / 2
                )
        return loss

    def get_fisher_diagonal(self, trainer, client):
        fishermax = 0.0001
        client.fisher_dict = {
            n: torch.zeros(p.shape).cuda()
            for n, p in client.model.named_parameters()
            if p.requires_grad
        }
        client.model.train()

        if trainer.cfg.datasets.format == "beton":
            it = iter(client.train_loader)
        else:
            it = client.train_loader

        iterable = tqdm(
            it,
            total=len(client.train_loader),
            desc=f"Client {client.idx} Epoch {client.current_epoch}",
            bar_format="\033[1m\033[94m{l_bar}{bar:50}\033[0m{r_bar}",
            unit="batches",
            unit_scale=True,
        )

        for batch in iterable:
            inputs, labels = batch
            trainer.state.inputs = inputs
            trainer.state.labels = labels
            client.optimizer.zero_grad()

            if trainer.cfg.datasets.format != "ffcv":
                inputs, labels = inputs.to(trainer.device), labels.to(trainer.device)

            # Normal FL training scenario
            if trainer.amp:
                with autocast():
                    # forward and loss_fn for most FL frameworks
                    trainer.state.outputs = client.model(inputs)

                    trainer.state.loss = trainer.loss_fn(trainer.state.outputs, labels)
                client.scaler.scale(trainer.state.loss).backward()
            else:
                trainer.state.outputs = client.model(inputs)
                trainer.state.loss = trainer.loss_fn(self.state.outputs, labels)
                # EVENT: on_backward_start
                trainer.state.inputs = inputs
                trainer.state.labels = labels
                for algo in trainer.algorithms:
                    algo.on_backward_start(client=client, trainer=self)
                trainer.state.loss.backward()

            for n, p in client.model.named_parameters():
                if p.grad is not None:
                    client.fisher_dict[n] += p.grad.pow(2).clone()

        for n, p in client.fisher_dict.items():
            client.fisher_dict[n] = p / len(client.train_loader)
            client.fisher_dict[n] = torch.min(
                client.fisher_dict[n], torch.tensor(fishermax)
            )
