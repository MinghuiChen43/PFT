# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from typing import TYPE_CHECKING, Any
import torch

from pft.callbacks.callback_base import Callback
from omegaconf import DictConfig

from pft.trainer.client import Client

from loguru import logger
import copy
from copy import deepcopy

from pft.utils.fedoptimizer import FedNovaOptimizer


# FedSoup with boosting masking
class FedNova(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            if trainer.cfg.recipes.optim.name != "SGD":
                raise ValueError(
                    "FedNova Not Supported for {}".format(
                        trainer.cfg.recipes.optim.name
                    )
                )

            client.optimizer = FedNovaOptimizer(
                client.model.parameters(),
                ratio=torch.FloatTensor([1 / trainer.cfg.fed.num_clients]),
                gmf=0,
                lr=trainer.cfg.recipes.optim.lr,
                momentum=trainer.cfg.recipes.optim.momentum,
                weight_decay=trainer.cfg.recipes.optim.weight_decay,
            )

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

        tau_coeff_list = []
        norm_grad_list = []
        num_sample_list = []
        for client in trainer.selected_clients:
            tau_coeff_list.append(client.tau_coeff)
            norm_grad_list.append(client.norm_grad)
            num_sample_list.append(len(client.train_loader.first_traversal_order))
        whole_dataset_length = sum(num_sample_list)
        whole_d = deepcopy(trainer.global_model.state_dict())
        for key in whole_d:
            whole_d[key] = 0.0

        coeff = 0.0
        for i in range(len(trainer.selected_clients)):
            d_param = norm_grad_list[i]
            for key in d_param:
                whole_d[key] += d_param[key] * num_sample_list[i] / whole_dataset_length
            coeff = (
                coeff + tau_coeff_list[i] * num_sample_list[i] / whole_dataset_length
            )

        updated_model = trainer.global_model.state_dict()
        for key in updated_model:
            if "num_batches_tracked" not in key:
                updated_model[key] -= coeff * whole_d[key]
        trainer.global_state_dict = deepcopy(updated_model)
        trainer.global_model.load_state_dict(updated_model)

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
        client.tau = 0

    def on_train_epoch_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        pass

    def on_backward_end(self, *args, **kwargs):
        client = kwargs["client"]
        client.tau += 1

    def on_optim_step_end(self, *args, **kwargs):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs):
        pass

    def on_train_val_end(self, *args, **kwargs):
        pass

    def on_train_loop_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        # tau coeffient
        tau_eff = (
            client.tau
            - client.optimizer.momentum
            * (1 - pow(client.optimizer.momentum, client.tau))
            / (1 - client.optimizer.momentum)
        ) / (1 - client.optimizer.momentum)
        client_para = client.model.state_dict()
        server_para = trainer.global_state_dict
        norm_grad = copy.deepcopy(server_para)
        for key in norm_grad:
            norm_grad[key] = torch.true_divide(
                server_para[key] - client_para[key], tau_eff
            )
        client.tau_coeff = tau_eff
        client.norm_grad = norm_grad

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
            if trainer.cfg.recipes.optim.name != "SGD":
                raise ValueError(
                    "FedNova Not Supported for {}".format(
                        trainer.cfg.recipes.optim.name
                    )
                )

            client.optimizer = FedNovaOptimizer(
                client.model.parameters(),
                ratio=torch.FloatTensor([1 / trainer.cfg.fed.num_clients]),
                gmf=0,
                lr=trainer.cfg.recipes.optim.lr,
                momentum=trainer.cfg.recipes.optim.momentum,
                weight_decay=trainer.cfg.recipes.optim.weight_decay,
            )
