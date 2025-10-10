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
import numpy as np

from utils.result_utils import trainable_params

from torch.optim import SGD, AdamW
from torch.cuda.amp import autocast


class APFL(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        clients = trainer.clients
        alpha = trainer.cfg.recipes.algorithms.apfl.alpha

        for client in clients:
            if trainer.amp:
                client.apfl_alpha = torch.tensor(
                    alpha, device=trainer.cfg.models.device
                ).half()
                client.apfl_alpha_lr = torch.tensor(
                    trainer.cfg.recipes.optim.lr, device=trainer.cfg.models.device
                ).half()
            else:
                client.apfl_alpha = torch.tensor(
                    alpha, device=trainer.cfg.models.device
                )
                client.apfl_alpha_lr = torch.tensor(
                    trainer.cfg.recipes.optim.lr, device=trainer.cfg.models.device
                )

            # auxillary model used for aggregation and downloading models
            client.apfl_aux_model = deepcopy(client.model)

            if trainer.cfg.recipes.optim.name == "SGD":
                client.apfl_aux_optimizer = SGD(
                    client.apfl_aux_model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    momentum=trainer.cfg.recipes.optim.momentum,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )
            elif trainer.cfg.recipes.optim.name == "Adam":
                client.apfl_aux_optimizer = AdamW(
                    client.apfl_aux_model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )
            else:
                raise ValueError("Not supported optimizer.")

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        state_dict = deepcopy(trainer.global_state_dict)
        client.apfl_aux_model.load_state_dict(state_dict)

        client.skip_download_model_flag = True

    def on_download_model_end(self, *args, **kwargs):
        pass

    def on_outer_train_loop_end(self, *args, **kwargs):
        pass

    def on_aggregate_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]

        for key in trainer.global_state_dict:
            trainer.global_state_dict[key] = 0.0

        # normal FL aggregation
        for client in trainer.selected_clients:
            # uploading local client models
            state_dict = deepcopy(client.apfl_aux_model.state_dict())

            for key in trainer.global_state_dict:
                trainer.global_state_dict[key] += client.weighting * state_dict[key]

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
        client = kwargs["client"]
        client.apfl_aux_model.train()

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
        trainer = kwargs["trainer"]
        client = kwargs["client"]

        client.apfl_aux_model.to(trainer.device)

        if trainer.amp:
            with autocast():
                apfl_aux_outputs = client.apfl_aux_model(trainer.state.inputs)
                apfl_aux_loss = trainer.loss_fn(apfl_aux_outputs, trainer.state.labels)
                client.scaler.scale(apfl_aux_loss).backward()
                client.scaler.step(client.apfl_aux_optimizer)
                client.scaler.update()
        else:
            apfl_aux_outputs = client.apfl_aux_model(trainer.state.inputs)
            apfl_aux_loss = trainer.loss_fn(apfl_aux_outputs, trainer.state.labels)
            apfl_aux_loss.backward()
            client.apfl_aux_optimizer.step()

        # https://github.com/MLOPTPSU/FedTorch/blob/b58da7408d783fd426872b63fbe0c0352c7fa8e4/fedtorch/comms/utils/flow_utils.py#L240
        # update APFL alpha
        grad_alpha = 0
        for aux_params, params in zip(
            client.apfl_aux_model.parameters(), client.model.parameters()
        ):
            diff = params - aux_params
            grad = (
                client.apfl_alpha * params.grad.data
                + (1 - client.apfl_alpha) * aux_params
            )
            grad_alpha += diff.contiguous().view(-1).T.dot(grad.contiguous().view(-1))

        grad_alpha += 0.02 * client.apfl_alpha
        client.apfl_alpha = client.apfl_alpha - client.apfl_alpha_lr * grad_alpha
        client.apfl_alpha = np.clip(client.apfl_alpha.item(), 0.0, 1.0)

        # exp decay alpha_lr
        client.apfl_alpha_lr *= 0.99

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        # update APFL personalized Model
        for aux_p, p in zip(
            client.apfl_aux_model.parameters(), client.model.parameters()
        ):
            p.data = (
                1 - client.apfl_alpha
            ) * p.data.clone() + client.apfl_alpha * aux_p.data.clone()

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
