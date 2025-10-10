# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any


"""
FedTrainer Event Framework
def fed_fit():
    # on_fit_start
    for round in comm_rounds:
        # on_comm_round_start
        for client in clients:
            # on_download_model_start
            download_model()
            # on_download_model_end

            train_loop(client)
        
        # on_aggregate_start
        aggregate()
        # on_aggregate_end

        val_loop()
        # on_aggregate_val_end()

    # on_fit_end

def train_loop:
    # on_train_loop_start
    for epoch in epochs:
        # on_train_epoch_start
        for batch in batches:
            # on_optim_zero_grad_start
            optimizer.zero_grad()
            # on_optim_zero_grad_end

            forward()

            # on_backward_start
            backward()
            # on_backward_end

            optimizer.step()
            # on_optim_step_end

            lr_scheduler.step()
            # on_train_batch_end
        # on_train_epoch_end

        train_val()
        # on_train_val_end()

        test_val()
        # on_train_test_val()

    # on_train_loop_end

def val_loop:
    # on_val_loop_start
    for batch in batches:
        # on_forward_start
        forward()
        # on_forward_end
    # on_val_loop_end

"""


class Callback(abc.ABC):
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

    def on_per_tuning_start(self, *args, **kwargs):
        pass

    def on_per_tuning_end(self, *args, **kwargs):
        pass
