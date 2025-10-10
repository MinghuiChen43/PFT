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
import torch
from torch.cuda.amp import autocast
from copy import deepcopy

from pft.models.basic_simplex import BasicSimplex
from torch.optim import SGD, AdamW

from pft.models.basic_model import get_model_arch
from pft.utils.fedoptimizer import FedNovaOptimizer


class PerFedConnect(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        pass

    def on_fit_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.simplex_sampling = False
            client.masking_enabled = False

    def on_per_tuning_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        for client in trainer.clients:
            client.simplex_sampling = False
            client.masking_enabled = False

    def on_comm_round_start(self, *args, **kwargs):
        pass

    def on_download_model_start(self):
        pass

    def on_download_model_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        client = kwargs["client"]
        # fixed base, and tuning head
        client.model.unfreeze_all()
        # client.model.freeze_base()
        trainer.pt_epoch = trainer.cfg.recipes.algorithms.fedsoup_dm.head_tuning_epochs

    def on_outer_train_loop_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]

        if (
            trainer.state.train_loop_mode == "personalized_tuning"
            or trainer.state.epoch
            >= trainer.comm_rounds
            - trainer.cfg.recipes.algorithms.fedsoup_dm.last_wa_epoch
        ):
            logger.info("Direct Local Fine-Tuning...")
            # tuning base and head with gradient masking
            client.model.unfreeze_all()

            # gradient masking local training
            logger.info("Start gradient masking...")
            client.masking_enabled = True

            model_copy = deepcopy(client.model)
            tuned_head_model = deepcopy(model_copy)

            num_dm_model = (
                trainer.cfg.recipes.algorithms.fedsoup_dm.ensembling_model_num
            )
            dm_model_list = []

            for vt in range(num_dm_model):
                # re-init tuned head model
                if trainer.cfg.recipes.algorithms.fedsoup_dm.share_init:
                    state_dict = deepcopy(tuned_head_model.state_dict())
                    client.model.load_state_dict(state_dict)

                trainer.train_loop(
                    client=client,
                    local_epochs=(
                        trainer.personalized_tuning_epochs * trainer.local_epochs
                    )
                    // trainer.cfg.recipes.algorithms.fedsoup_dm.ensembling_model_num,
                )

                model_copy = deepcopy(client.model)
                dm_model_list.append(deepcopy(model_copy))

            # merge dm model
            merged_dm_model = deepcopy(dm_model_list[0])
            for dm_idx, dm_model in enumerate(dm_model_list):
                for new_param, param in zip(
                    merged_dm_model.parameters(), dm_model.parameters()
                ):
                    if dm_idx == 0:
                        new_param.data.zero_()
                    new_param.data += (1 / len(dm_model_list)) * param.data.clone()

            # connect local and global model
            logger.info("Enabling simplex sampling inference...")

            logger.info("Using local model soup...")
            client.model = BasicSimplex(
                deepcopy(client.model),
                num_vertices=1,
                fixed_points=[False],
                no_simplex_head=trainer.cfg.recipes.algorithms.fedsoup_dm.no_simplex_head,
            )

            # freezing head layer when applying soup in FL training
            if trainer.cfg.recipes.algorithms.fedsoup_dm.no_simplex_head:
                client.model.freeze_head()

            client.simplex_sampling = True

            logger.info("Turn off gradient masking...")
            client.masking_enabled = False

            logger.info("Adding diverse merged local model...")
            client.model.update_vertex(
                given_model=deepcopy(merged_dm_model), vertex_idx=-1
            )

            logger.info("Adding best global model (tuned head)...")
            client.model.add_vertex(given_model=deepcopy(tuned_head_model))

            fixed_flag_list = [True, True]

            # release GPU memory
            del tuned_head_model, merged_dm_model, model_copy

            for _ in range(trainer.cfg.recipes.algorithms.fedsoup_dm.bridge_model_num):
                # add updated vertex
                client.model.add_vertex()
                fixed_flag_list[-1] = True
                fixed_flag_list.append(False)
                client.model._fix_points(fixed_flag_list)

                client.model.unfreeze_all()

                # currently only support SGD and Adam for simplex ensembling
                if trainer.cfg.recipes.name == "fednova":
                    client.optimizer = FedNovaOptimizer(
                        client.model.parameters(),
                        ratio=torch.FloatTensor([1 / trainer.cfg.fed.num_clients]),
                        gmf=0,
                        lr=trainer.cfg.recipes.optim.lr,
                        momentum=trainer.cfg.recipes.optim.momentum,
                        weight_decay=trainer.cfg.recipes.optim.weight_decay,
                    )
                else:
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

                trainer.train_loop(
                    client=client,
                    local_epochs=(
                        trainer.personalized_tuning_epochs * trainer.local_epochs
                    ),
                )

            client.model.unsimplex()
            state_dict = deepcopy(client.model.base_vertex.state_dict())
            client.model = get_model_arch(trainer.cfg)
            client.model.load_state_dict(state_dict)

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

        if client.masking_enabled:
            # gen mask depend on mask_interval
            sparsity_ratio = trainer.cfg.recipes.algorithms.fedsoup_dm.sparsity_ratio
            pruning_algo = trainer.cfg.recipes.algorithms.fedsoup_dm.pruning_algo
            # gen_mask method in the simplex model
            client.gen_mask(sparsity_ratio=sparsity_ratio, algo=pruning_algo)

    def on_train_epoch_start(self, *args, **kwargs) -> None:
        pass

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        if client.simplex_sampling:
            n_simplex_sampling = (
                trainer.cfg.recipes.algorithms.fedsoup_dm.n_simplex_sampling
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
            if hasattr(trainer.cfg.recipes.algorithms.fedsoup_dm, "vol_reg_coeff"):
                vol_reg_coeff = trainer.cfg.recipes.algorithms.fedsoup_dm.vol_reg_coeff
                trainer.state.loss -= vol_reg_coeff * client.model.total_volume()

    def on_backward_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        if client.masking_enabled:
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
