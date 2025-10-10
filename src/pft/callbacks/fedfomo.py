# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
import torch
import numpy as np
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from loguru import logger

from copy import deepcopy


class FedFomo(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.last_round_model = deepcopy(client.model)

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]

        # sample model_num clients
        fomo_model_num = trainer.cfg.recipes.algorithms.fedfomo.model_num
        client_sampled_num = len(trainer.selected_clients)
        if fomo_model_num > client_sampled_num:
            raise ValueError(
                "FedFomo sampled model num should be less than client sampled num."
            )
        fomo_model_idx = np.random.choice(
            trainer.client_sampling_idx, fomo_model_num, replace=False
        )

        # calculate interpolation weights based local validation set
        trainer.val_loop(
            dataset_client_idx=client.idx, given_model=client.last_round_model
        )
        _, last_round_val_loss = trainer.state.val_loss

        weighting_list = []
        for model_idx in fomo_model_idx:
            param_diff = []
            other_model = trainer.clients[model_idx].model
            for param_n, param_i in zip(
                other_model.parameters(), client.last_round_model.parameters()
            ):
                param_diff.append((param_n - param_i).view(-1))
            param_diff = torch.cat(param_diff)

            _, other_val_loss = trainer.val_loop(
                dataset_client_idx=client.idx,
                model_client_idx=fomo_model_idx[model_idx],
            )
            val_loss_diff = last_round_val_loss - other_val_loss
            weighting_list.append(val_loss_diff / (torch.norm(param_diff) + 1e-5))

        # replace less than 0 value as 0
        weighting_list = torch.maximum(weighting_list, torch.tensor(0))

        # normalizing weighting list
        w_sum = torch.sum(weighting_list)
        weighting_list = [w / w_sum for w in weighting_list]

        # aggreate weighted smpled client as downloaded model
        local_state_dict = trainer.global_state_dict
        for key in local_state_dict:
            local_state_dict[key] = 0.0

        for idx, model_idx in enumerate(fomo_model_idx):
            fomo_model = trainer.clients[model_idx].model
            # uploading local client models
            state_dict = deepcopy(fomo_model.state_dict())
            for key in local_state_dict:
                local_state_dict[key] += weighting_list[idx] * state_dict[key]

        client.last_round_model = deepcopy(client.model)
        client.model.load_state_dict(local_state_dict)

        client.skip_download_model_flag = True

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
