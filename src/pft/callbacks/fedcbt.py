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

from pft.models.basic_simplex import BasicSimplex
from torch.optim import SGD, AdamW

from pft.models.basic_model import get_model_arch
from pft.utils.fedoptimizer import FedNovaOptimizer


class FedCBT(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        self.model_list = []
        self.masking = True
        self.post_tuning = False

    def on_fit_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        trainer.skip_init_per_tuning = (
            trainer.cfg.recipes.algorithms.fedcbt.skip_init_per_tuning
        )

    def on_per_tuning_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        trainer.skip_init_per_tuning = (
            trainer.cfg.recipes.algorithms.fedcbt.skip_init_per_tuning
        )

        # bit tuning
        # for client in trainer.clients:
        #     for name, param in client.model.named_parameters():
        #         if 'weight' in name:
        #             param.requires_grad = False


        # sandwich tuning
        for client in trainer.clients:
            # set first layer tunable
            w_count = 0
            b_count = 0
            for name, param in client.model.named_parameters():
                if "weight" in name and w_count == 0:
                    param.requires_grad = True
                    w_count += 1
                if "bias" in name and b_count == 0:
                    param.requires_grad = True
                    b_count += 1
                else:
                    param.requires_grad = False
                    

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self):
        pass

    def on_download_model_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]

    def on_outer_train_loop_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        if (
            trainer.state.train_loop_mode == "personalized_tuning"
            or trainer.state.epoch
            >= trainer.comm_rounds - trainer.cfg.recipes.algorithms.fedcbt.last_wa_epoch
        ):
            logger.info("Connecting based tuning...")

            self.masking = False
            self.post_tuning = True

            for name, param in client.model.named_parameters():
                param.requires_grad = True

            self.model_list = []

            for _ in range(trainer.cfg.recipes.algorithms.fedcbt.bridge_model_num):
                client.model.load_state_dict(trainer.global_state_dict)

                if trainer.state.train_loop_mode == "personalized_tuning":
                    local_epochs = trainer.personalized_tuning_epochs
                else:
                    local_epochs = trainer.local_epochs

                # sandwich tuning
                for param in client.model.parameters():
                    param.requires_grad = False
                for name, param in client.model.named_parameters():
                    if "head" in name:
                        param.requires_grad = True

                trainer.train_loop(
                    client=client,
                    local_epochs=local_epochs,
                )

                # sandwich tuning
                # let all layer tunable
                for param in client.model.parameters():
                    param.requires_grad = True

                trainer.train_loop(
                    client=client,
                    local_epochs=local_epochs,
                )

                model_copy = deepcopy(client.model).cpu()
                self.model_list.append(model_copy)

            merged_model = deepcopy(self.model_list[0]).cpu()
            for m_idx, m_model in enumerate(self.model_list):
                m_model.cpu()
                for new_param, param in zip(
                    merged_model.parameters(), m_model.parameters()
                ):
                    if m_idx == 0:
                        new_param.data.zero_()
                    new_param.data += (1 / len(self.model_list)) * param.data.clone()
            client.model.load_state_dict(merged_model.state_dict())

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
        algo = trainer.cfg.recipes.algorithms.fedcbt.sparsity_algo
        sparsity_ratio = trainer.cfg.recipes.algorithms.fedcbt.sparsity_ratio

        # decay_rate = trainer.state.round / trainer.comm_rounds
        # sparsity_ratio *= decay_rate

        client.gen_mask(sparsity_ratio=sparsity_ratio, algo=algo)

    def on_train_epoch_start(self, *args, **kwargs) -> None:
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        # if len(self.model_list) > 0:
        #     num_models = len(self.model_list)
        #     coeff = -torch.rand(num_models + 1).log()
        #     coeff =  coeff / coeff.sum()            

        #     mid_model = deepcopy(client.model).to(trainer.device)
        #     for mid_param, param in zip(mid_model.parameters(), client.model.parameters()):
        #         mid_param.data = coeff[0] * param.data

        #     for vm_idx, vm in enumerate(self.model_list):
        #         vm.to(trainer.device)
        #         for mid_param, vm_param in zip(mid_model.parameters(), vm.parameters()):
        #             mid_param.data += coeff[vm_idx + 1] * vm_param.data 
        

        loss_coeff = trainer.cfg.recipes.algorithms.fedcbt.connecting_loss_coeff

        if loss_coeff != 0.0:
            # pick random point on path
            interpolated_coeff = 0.5 + 0.5 * (torch.randn(1)).clip(-0.5, 0.5)[0]
            if trainer.amp:
                interpolated_coeff = interpolated_coeff.half()

            interpolated_model = deepcopy(client.model).to(trainer.device)
            trainer.global_model.to(trainer.device)

            for l_param, g_param, i_param in zip(
                client.model.parameters(),
                trainer.global_model.parameters(),
                interpolated_model.parameters(),
            ):
                i_param.data = (
                    interpolated_coeff * l_param.data
                    + (1 - interpolated_coeff) * g_param.data
                )

            # calculate connecting loss
            if trainer.amp:
                with autocast():
                    i_outputs = interpolated_model(trainer.state.inputs)
                    trainer.state.loss += loss_coeff * trainer.loss_fn(i_outputs, trainer.state.labels)
            else:
                i_outputs = interpolated_model(trainer.state.inputs)
                trainer.state.loss += loss_coeff * trainer.loss_fn(i_outputs, trainer.state.labels)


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
