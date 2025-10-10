# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
import os
from collections import OrderedDict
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
from pft.utils.fedoptimizer import MaskLocalAltSGD


class FedSelect(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        self.client_masks = {}  # Binary masks for each client
        self.client_state_dicts = {}  # Model states for each client
        self.server_weights = OrderedDict()  # Aggregated global weights
        self.server_accumulate_mask = OrderedDict()  # Mask accumulator
        self.lottery_ticket_convergence = []  # History of mask updates
        self.prune_rate = 80 / 100  # % of parameters to personalize per round
        self.prune_target = 25 / 100  # Target sparsity
        self.lth_iters = 1  # Mask update frequency
        self.masking = True

    def on_fit_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        self.cfg = trainer.cfg
        self.model = deepcopy(trainer.global_model)
        self.com_rounds = self.cfg.fed.comm_rounds

        self.client_masks = {client: self.init_mask_one(client.model) for client in trainer.clients}
        self.client_state_dicts = {client: deepcopy(self.model.state_dict()) for client in trainer.clients}

    def on_comm_round_start(self, *args, **kwargs):
        self.server_weights = OrderedDict()
        self.server_accumulate_mask = OrderedDict()

    def on_download_model_start(self):
        client = kwargs["client"]
        client.model.load_state_dict(self.client_state_dicts[client])

    def on_download_model_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]

    def on_outer_train_loop_end(self, *args, **kwargs):
        pass

    def on_aggregate_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client_mask = self.client_masks[client]
            client_weights = client.model.state_dict()
            self.server_accumulate_mask = self.add_masks(self.server_accumulate_mask, client_mask)
            self.server_weights = self.add_server_weights(self.server_weights, client_weights, client_mask)

    def on_aggregate_end(self, *args, **kwargs):
        self.server_weights = self.div_server_weights(self.server_weights, self.server_accumulate_mask)
        for client in self.client_masks:
            self.client_state_dicts[client] = self.broadcast_server_to_client_initialization(
                self.server_weights, self.client_masks[client], self.client_state_dicts[client]
            )

    def on_aggregate_val_end(self, *args, **kwargs):
        pass

    def on_fit_end(self, *args, **kwargs):
        pass

    def on_train_loop_start(self, *args, **kwargs) -> None:
        pass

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
        device = kwargs["trainer"].device
        client = kwargs["client"]
        mask = self.client_masks[client]
        for name, param in client.model.named_parameters():
            if name in mask:
                param.data *= mask[name].to(device)

    def on_train_val_end(self, *args, **kwargs):
        pass

    def on_train_loop_end(self, *args, **kwargs) -> None:
        # TODO Check GFL stage implementation
        client = kwargs["client"]
        trainer = kwargs["trainer"]


    def on_val_loop_start(self, *args, **kwargs):
        pass

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs):
        pass

    def on_val_loop_end(self, *args, **kwargs):
        pass
    
    def init_mask_one(self, model):
        """Initialize a binary mask of zeros for the model."""
        return OrderedDict((name, torch.ones_like(param)) for name, param in model.named_parameters())

    def add_masks(self, server_dict, client_dict):
        """Accumulate masks from clients."""
        for key in client_dict.keys():
            if key not in server_dict:
                server_dict[key] = deepcopy(client_dict[key])
            else:
                server_dict[key] += client_dict[key]
        return server_dict

    def add_server_weights(self, server_weights, client_weights, client_mask):
        """Accumulate weights based on client masks."""
        for key in client_weights.keys():
            mask = client_mask[key]
            if key not in server_weights:
                server_weights[key] = client_weights[key] * mask
            else:
                server_weights[key] += client_weights[key] * mask
        return server_weights

    def div_server_weights(self, server_weights, server_mask):
        """Normalize server weights by the number of contributing clients."""
        for key in server_weights.keys():
            server_weights[key] /= torch.maximum(server_mask[key], torch.tensor(1.0))
        return server_weights

    def broadcast_server_to_client_initialization(self, server_weights, mask, client_weights):
        """Broadcast server weights to clients for global parameters."""
        for key in client_weights.keys():
            client_weights[key][mask[key] == 0] = server_weights[key][mask[key] == 0]
        return client_weights

    def delta_update(self, prune_rate, current_state_dict, prev_state_dict, mask, bound=0.8):
        """Update client mask based on parameter changes."""
        for key, param in current_state_dict.items():
            if "weight" in key or "bias" in key:
                delta = torch.abs(param - prev_state_dict[key])
                cutoff = torch.quantile(delta, 1 - prune_rate)
                new_mask = (delta > cutoff).float()
                bound_tensor = torch.tensor(bound, dtype=mask[key].dtype, device=mask[key].device)
                mask[key] = torch.minimum(mask[key] + new_mask, bound_tensor)
        return mask
