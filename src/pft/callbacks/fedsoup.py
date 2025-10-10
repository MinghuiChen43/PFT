# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from omegaconf import DictConfig

from pft.trainer.client import Client

from loguru import logger
import copy


class FedSoup(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        pass

    def on_fit_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.per_global_model_num = 0
            client.per_global_model = None
            client.last_global_model = None
            client.wa_model = None
            client.update_wa_model = None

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

    def on_train_loop_start(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        client.last_global_model = copy.deepcopy(client.model)
        client.last_global_model.load_state_dict(client.model.state_dict())

    def on_train_epoch_start(self, *args, **kwargs) -> None:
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

    def on_train_epoch_end(self, *args, **kwargs) -> None:
        pass

    def on_train_val_end(self, *args, **kwargs):
        pass

    def on_train_loop_end(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        if (
            client.current_epoch
            > trainer.cfg.recipes.algorithms.fedsoup.wa_alpha
            * trainer.comm_rounds
            * trainer.local_epochs
        ):
            logger.info("Begin Weight Averaging......")

            if client.per_global_model_num == 0:
                client.per_global_model = copy.deepcopy(client.model)
                client.per_global_model.load_state_dict(
                    client.last_global_model.state_dict()
                )

            client.wa_model = copy.deepcopy(client.model)
            client.update_wa_model = copy.deepcopy(client.model)

            client.wa_model.load_state_dict(client.model.state_dict())
            client.update_wa_model.load_state_dict(client.model.state_dict())
            
            client.wa_model.to("cpu")
            client.update_wa_model.to("cpu")
            client.per_global_model.to("cpu")
            client.last_global_model.to("cpu")
            
            for wa_param, u_wa_param, global_param, last_global_param in zip(
                client.wa_model.parameters(),
                client.update_wa_model.parameters(),
                client.per_global_model.parameters(),
                client.last_global_model.parameters(),
            ):
                wa_param.data = wa_param.data.clone() * (
                    1.0 / (client.per_global_model_num + 1.0)
                ) + global_param.data.clone() * (
                    client.per_global_model_num / (client.per_global_model_num + 1.0)
                )
                u_wa_param.data = (
                    u_wa_param.data.clone()
                    * (1.0 / (client.per_global_model_num + 2.0))
                    + global_param.data.clone()
                    * (
                        client.per_global_model_num
                        / (client.per_global_model_num + 2.0)
                    )
                    + last_global_param.data.clone()
                    * (1.0 / (client.per_global_model_num + 2.0))
                )
                # preparing for updated per_global_model
                last_global_param.data = (1.0 / (client.per_global_model_num + 1.0)) * (
                    client.per_global_model_num * global_param.data.clone()
                    + last_global_param.data.clone()
                )

            wa_acc, _ = trainer.val_loop(
                dataset_client_idx=client.idx,
                epoch=client.current_epoch,
                given_model=client.wa_model,
            )
            update_wa_acc, _ = trainer.val_loop(
                dataset_client_idx=client.idx,
                epoch=client.current_epoch,
                given_model=client.update_wa_model,
            )
            logger.info(f"Original Weight Averaging Accuracy: {wa_acc:.4f}")
            logger.info(f"Updated Weight Averaging Accuracy: {update_wa_acc:.4f}")

            if update_wa_acc > wa_acc:
                logger.info("Update Personalized Global Model......")
                client.model.load_state_dict(client.update_wa_model.state_dict())
                client.per_global_model.load_state_dict(
                    client.last_global_model.state_dict()
                )
                client.per_global_model_num += 1
                logger.info("Client ID: {client.idx}")
                logger.info(
                    "Personalized Global Model Num: {client.per_global_model_num}"
                )
            else:
                logger.info("Remain the same Personalized Global Model.")
                client.model.load_state_dict(client.wa_model.state_dict())

            client.last_global_model = None
            client.wa_model = None
            client.update_wa_model = None

    def on_val_loop_start(self, *args, **kwargs):
        pass

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs):
        pass

    def on_val_loop_end(self, *args, **kwargs):
        pass
