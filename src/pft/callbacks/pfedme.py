# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, OrderedDict

from pft.callbacks.callback_base import Callback
from loguru import logger

import torch

from utils.result_utils import trainable_params


class pFedMe(Callback):
    # TODO: Evaluation
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        clients = trainer.clients

        for client in clients:
            client.local_parameters = trainable_params(client.model, detach=True)
            client.skip_optimizer_step_flag = True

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

        weight_clients = []
        local_params_clients = []
        for client in trainer.selected_clients:
            weight_clients.append(client.weighting)
            local_params_clients.append(deepcopy(client.local_parameters))

        weights = torch.tensor(weight_clients, device=trainer.device) / sum(
            weight_clients
        )
        aggregated_params = [
            torch.sum(weights * torch.stack(params, dim=-1), dim=-1)
            for params in zip(*local_params_clients)
        ]

        for param_prev, param_new in zip(
            trainer.global_state_dict.values(), aggregated_params
        ):
            if param_prev.requires_grad:
                param_prev.data = (
                    (1 - trainer.cfg.recipes.algorithms.pfedme.beta) * param_prev
                    + trainer.cfg.recipes.algorithms.pfedme.beta * param_new
                )
        trainer.global_model.load_state_dict(trainer.global_state_dict)

        # skip normal aggregate
        trainer.skip_aggregate_flag = True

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
        trainer = kwargs["trainer"]
        client = kwargs["client"]

        # pFedMe forward k times
        for _ in range(trainer.cfg.recipes.algorithms.pfedme.k):
            trainer.state.outputs = client.model(trainer.state.inputs)
            trainer.state.loss = trainer.loss_fn(
                trainer.state.outputs, trainer.state.labels
            )
            trainer.state.loss.backward()
            client.optimizer.step(client.local_parameters)

            for param_p, param_l in zip(
                trainable_params(client.model), client.local_parameters
            ):
                param_l.data = (
                    param_l.data
                    - trainer.cfg.recipes.algorithms.pfedme.lamda
                    * trainer.cfg.recipes.optim.lr
                    * (param_l.data - param_p.data)
                )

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
