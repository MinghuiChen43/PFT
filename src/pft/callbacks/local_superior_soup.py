# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
from typing import TYPE_CHECKING, Any
from pft.callbacks.callback_base import Callback

from copy import deepcopy
from loguru import logger
from torch.cuda.amp import autocast

from torch.optim import SGD, AdamW
from pft.models.basic_simplex import BasicSimplex


class LocalSuperiorSoup(Callback):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Stub signature for pyright
        del args, kwargs  # unused
        pass

    def on_fit_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]

        for client in trainer.clients:
            client.skip_download_model_flag = True
            client.init_model = deepcopy(trainer.global_model)

    def on_comm_round_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]

        for client in trainer.clients:
            # initialize simplex ensembling model with one vertex
            client.model = BasicSimplex(client.init_model)

            for key in trainer.global_state_dict:
                if "weight" in key or "bias" in key:
                    client.model.base_vertex.state_dict()[key + "_vertex_0"] = trainer.global_state_dict[key]   

            # currently only support SGD and Adam for simplex ensembling
            if trainer.cfg.recipes.optim.name == "SGD":
                client.optimizer = SGD(
                    client.model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    momentum=trainer.cfg.recipes.optim.momentum,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )
            elif trainer.cfg.recipes.optim.name == "Adam":
                client.optimizer = AdamW(
                    client.model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        pass

    def on_outer_train_loop_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        num_vertices = trainer.cfg.recipes.algorithms.local_superior_soup.num_vertices
        fixed_flag_list = [False]
        for vt in range(num_vertices - 1):
            fixed_flag_list[-1] = True
            fixed_flag_list.append(False)
            logger.info("Adding new vert...")
            client.model.add_vertex()
            client.model._fix_points(fixed_flag_list)

            # currently only support SGD and Adam for simplex ensembling
            if trainer.cfg.recipes.optim.name == "SGD":
                client.optimizer = SGD(
                    client.model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    momentum=trainer.cfg.recipes.optim.momentum,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )
            elif trainer.cfg.recipes.optim.name == "Adam":
                client.optimizer = AdamW(
                    client.model.parameters(),
                    lr=trainer.cfg.recipes.optim.lr,
                    weight_decay=trainer.cfg.recipes.optim.weight_decay,
                )

            trainer.train_loop(client=client)


    def on_aggregate_start(self, *args, **kwargs):
        trainer = kwargs["trainer"]

        trainer.global_state_dict = trainer.global_model.state_dict()

        # zeroing
        for key in trainer.global_state_dict:
            trainer.global_state_dict[key] = 0.0

        # normal FL aggregation
        for client in trainer.selected_clients:
            client.model.unsimplex()
            
            # uploading local client models
            state_dict = deepcopy(client.model.state_dict())

            for key in trainer.global_state_dict:
                trainer.global_state_dict[key] += client.weighting * state_dict["base_vertex." + key]

        trainer.global_model.load_state_dict(trainer.global_state_dict)
         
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
        pass

    def on_backward_start(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        if client.model.num_vertices == 1:
            init_reg_coeff = (
                trainer.cfg.recipes.algorithms.local_superior_soup.init_reg_coeff
            )
            trainer.state.loss += init_reg_coeff * client.model.dist_from_init()
        else:
            n_simplex_sampling = (
                trainer.cfg.recipes.algorithms.local_superior_soup.n_simplex_sampling
            )
            for _ in range(n_simplex_sampling - 1):
                if trainer.amp:
                    with autocast():
                        new_outputs = client.model(trainer.state.inputs)
                        trainer.state.loss += trainer.loss_fn(
                            new_outputs, trainer.state.labels
                        )
                else:
                    new_outputs = client.model(trainer.state.inputs)
                    trainer.state.loss += trainer.loss_fn(
                        new_outputs, trainer.state.labels
                    )
            trainer.state.loss.div(n_simplex_sampling)
            init_reg_coeff = (
                trainer.cfg.recipes.algorithms.local_superior_soup.init_reg_coeff
            )
            trainer.state.loss += init_reg_coeff * client.model.dist_from_init()
            vol_reg_coeff = (
                trainer.cfg.recipes.algorithms.local_superior_soup.vol_reg_coeff
            )
            trainer.state.loss -= vol_reg_coeff * client.model.total_volume()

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
