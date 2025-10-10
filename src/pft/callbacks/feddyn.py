# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
import torch
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from loguru import logger

from copy import deepcopy


class FedDyn(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        trainer.server_update_delta = deepcopy(self.global_model)
        trainer.global_model_param_vector = self.model_parameter_vector(
            deepcopy(self.model)
        )

        for client in trainer.clients:
            client.old_grad = torch.zeros_like(deepcopy(trainer.model_param_vector))

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        pass

    def on_outer_train_loop_end(self, *args, **kwargs):
        pass

    def on_aggregate_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]

        # update last server model and client model update difference
        model_delta = deepcopy(trainer.global_model)
        for param in model_delta.parameters():
            param.data = torch.zeros_like(param.data)

        selected_client_num = len(trainer.selected_clients)
        for _, client in enumerate(trainer.selected_clients):
            for server_param, client_param, delta_param in zip(
                trainer.global_model.parameters(),
                client.model.parameters(),
                model_delta.parameters(),
            ):
                delta_param.data += (client_param - server_param) / selected_client_num

        for state_param, delta_param in zip(
            trainer.server_update_delta.parameters(), model_delta.parameters()
        ):
            state_param.data -= trainer.cfg.recipes.algorithm.feddyn.alpha * delta_param

        del model_delta

    def on_aggregate_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        # Server dynamic aggregation
        for server_param, delta_param in zip(
            trainer.global_model.parameters(), trainer.server_update_delta.parameters()
        ):
            server_param.data -= (
                1 / trainer.cfg.recipes.algorithm.feddyn.alpha
            ) * delta_param

        # preparation for vector like global model
        trainer.global_model_param_vector = self.model_parameter_vector(
            deepcopy(trainer.global_model)
        )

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

        alpha = trainer.cfg.recipes.algorithms.feddyn.alpha
        local_param_vector = self.model_parameter_vector(client.model)

        trainer.state.loss += (
            alpha
            / 2
            * torch.norm(local_param_vector - trainer.global_model_param_vector, 2)
        )
        trainer.state.loss -= torch.dot(local_param_vector, client.old_grad)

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
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        alpha = trainer.cfg.recipes.algorithms.feddyn.alpha
        local_param_vector = self.model_parameter_vector(client.model).detach()
        client.old_grad = client.old_grad - alpha * (
            local_param_vector - trainer.global_model_param_vector
        )

    def on_val_loop_start(self, *args, **kwargs):
        pass

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs):
        pass

    def on_val_loop_end(self, *args, **kwargs):
        pass

    def model_parameter_vector(model):
        param = [p.view(-1) for p in model.parameters()]
        return torch.cat(param, dim=0)
