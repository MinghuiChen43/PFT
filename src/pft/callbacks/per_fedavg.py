# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any

from pft.callbacks.callback_base import Callback
from loguru import logger
from copy import deepcopy
from collections import OrderedDict


class PerFedAvg(Callback):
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
        pass

    def on_backward_end(self, *args, **kwargs):
        # pass
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        if client.current_step % 2 == 0:
            if hasattr(client.model, "base_vertex") and "base_vertex" not in next(
                iter(client_state_dict.keys())
            ):
                new_state_dict = OrderedDict()
                client_state_dict = client.model.state_dict()
                for name, para in client_state_dict.items():
                    new_name = (
                        "base_vertex."
                        + name
                        + "_vertex_"
                        + str(kwargs["client"].model.num_vertices - 1)
                    )
                    new_state_dict[new_name] = client_state_dict[name]
                client.last_model_state_dict = deepcopy(new_state_dict)
            else:
                client.last_model_state_dict = deepcopy(client.model.state_dict())
        else:
            if hasattr(client.model, "base_vertex") and "base_vertex" not in next(
                iter(client.last_model_state_dict.keys())
            ):
                new_state_dict = OrderedDict()
                for name, para in client.last_model_state_dict.items():
                    new_name = (
                        "base_vertex."
                        + name
                        + "_vertex_"
                        + str(kwargs["client"].model.num_vertices - 1)
                    )
                    new_state_dict[new_name] = client.last_model_state_dict[name]
                breakpoint()
                client.last_model_state_dict = new_state_dict
            client.model.load_state_dict(client.last_model_state_dict)

    def on_optim_step_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        # omit last update, if the number of total step per epoch is odd
        if (client.current_step + 1) % 2 == 1 and (client.current_step + 1) % len(
            client.train_loader
        ) == 0:
            client.model.load_state_dict(client.last_model_state_dict)
            # client.model.state_dict() = deepcopy(client.last_model_state_dict)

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
