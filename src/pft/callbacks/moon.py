# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
from copy import deepcopy

import numpy as np
import torch
import tqdm
import torch.nn.functional as F
from torch.cuda.amp import autocast
from pft.callbacks.callback_base import Callback


class Moon(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.old_model = deepcopy(client.model)
            client.global_model = trainer.global_model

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
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        tau = trainer.cfg.recipes.algorithms.moon.tau

        client.old_model.to(trainer.device)
        client.global_model.to(trainer.device)

        if trainer.amp:
            with autocast():
                if hasattr(client.model, "base_vertex"):
                    trainer.state.rep = client.model.base_vertex.base(
                        trainer.state.inputs
                    )
                else:
                    trainer.state.rep = client.model.base(trainer.state.inputs)
                rep_old = client.old_model.base(trainer.state.inputs).detach()
                rep_global = client.global_model.base(trainer.state.inputs).detach()
                loss_con = -torch.log(
                    torch.exp(F.cosine_similarity(trainer.state.rep, rep_global) / tau)
                    / (
                        torch.exp(
                            F.cosine_similarity(trainer.state.rep, rep_global) / tau
                        )
                        + torch.exp(
                            F.cosine_similarity(trainer.state.rep, rep_old) / tau
                        )
                    )
                )
                trainer.state.loss += (
                    trainer.cfg.recipes.algorithms.moon.mu * torch.mean(loss_con)
                )
        else:
            trainer.state.rep = client.model.base(trainer.state.inputs)
            rep_old = client.old_model.base(trainer.state.inputs).detach()
            rep_global = client.global_model.base(trainer.state.inputs).detach()
            loss_con = -torch.log(
                torch.exp(F.cosine_similarity(trainer.state.rep, rep_global) / tau)
                / (
                    torch.exp(F.cosine_similarity(trainer.state.rep, rep_global) / tau)
                    + torch.exp(F.cosine_similarity(trainer.state.rep, rep_old) / tau)
                )
            )
            trainer.state.loss += trainer.cfg.recipes.algorithms.moon.mu * torch.mean(
                loss_con
            )
        client.old_model.to("cpu")
        client.global_model.to("cpu")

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
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.old_model = deepcopy(client.model)
            client.global_model = trainer.global_model
