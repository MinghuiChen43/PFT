# Copyright 2022 MosaicML Composer authors
# SPDX-License-Identifier: Apache-2.0

"""Base module for callbacks."""
from __future__ import annotations
import abc
import os
from copy import deepcopy
import time
import threading
import numpy as np
import torch

from typing import TYPE_CHECKING, Any, Tuple

from pft.callbacks.callback_base import Callback
from omegaconf import OmegaConf, DictConfig
from comet_ml import Experiment, OfflineExperiment

from loguru import logger

from pft.trainer.client import Client


class CometLogger(Callback):
    def __init__(self, cfg: DictConfig) -> None:
        logger.info("Init CometML Cloud Logger......")
        if cfg.monitors.comet_ml.offline:
            self.experiment = OfflineExperiment(
                project_name=cfg.monitors.comet_ml.project_name,
            )
        else:
            self.experiment = Experiment(
                api_key=cfg.monitors.comet_ml.api_key,
                project_name=cfg.monitors.comet_ml.project_name,
            )
        self.experiment.log_parameters(OmegaConf.to_container(cfg))
        self.per_local_val_acc_client_list = []
        self.per_local_test_acc_client_list = []
        self.per_global_test_acc_client_list = []

    def on_fit_start(self, *args, **kwargs):
        pass

    def on_comm_round_start(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        round = trainer.state.round
        logger.info(f"On communication round {round} start...")
        self.per_local_val_acc_client_list = []

        self.per_local_test_acc_client_list = []
        self.per_global_test_acc_client_list = []

    def on_download_model_start(self, *args, **kwargs):
        pass

    def on_download_model_end(self, *args, **kwargs):
        pass

    def on_outer_train_loop_end(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        round = trainer.state.round
        logger.info(f"Communication round {round} before aggregation...")
        self.per_local_val_acc_client_list = []
        # report local global avg of all clients
        if len(self.per_local_val_acc_client_list) > 0:
            local_val_acc_avg = sum(self.per_local_val_acc_client_list) / len(
                self.per_local_val_acc_client_list
            )
            key = "per_local_val_acc_client_avg"
            key = trainer.state.train_loop_mode + "_" + key
            self.experiment.log_metric(key, local_val_acc_avg, epoch=round)
            logger.info(
                f"Personalized Local Val Acc Client-Level Avg: {local_val_acc_avg:.4f}"
            )

        if len(self.per_global_test_acc_client_list) > 0:
            global_test_acc_avg = sum(self.per_global_test_acc_client_list) / len(
                self.per_global_test_acc_client_list
            )
            key = "per_global_test_acc_client_avg"
            key = trainer.state.train_loop_mode + "_" + key
            self.experiment.log_metric(key, global_test_acc_avg, epoch=round)
            logger.info(
                f"Personalized Global Test Acc Client-Level Avg: {global_test_acc_avg:.4f}"
            )

        if len(self.per_local_test_acc_client_list) > 0:
            local_test_acc_avg = sum(self.per_local_test_acc_client_list) / len(
                self.per_local_test_acc_client_list
            )
            key = "per_local_test_acc_client_avg"
            key = trainer.state.train_loop_mode + "_" + key
            self.experiment.log_metric(key, local_test_acc_avg, epoch=round)
            logger.info(
                f"Personalized Local Test Acc Client-Level Avg: {local_test_acc_avg:.4f}"
            )

    def on_aggregate_start(self, *args, **kwargs) -> None:
        pass

    def on_aggregate_val_end(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        round, acc_list, loss_list = (
            trainer.state.round,
            trainer.state.acc_list,
            trainer.state.loss_list,
        )
        if len(acc_list) > 0 and len(loss_list) > 0:
            global_val_acc_avg = sum(acc_list) / len(acc_list)
            global_val_loss_avg = sum(loss_list) / len(loss_list)
            key0 = "global_val_acc_avg"
            key0 = trainer.state.train_loop_mode + "_" + key0
            key1 = "global_val_loss_avg"
            key1 = trainer.state.train_loop_mode + "_" + key1
            log_info = {
                key0: global_val_acc_avg,
                key1: global_val_loss_avg,
            }
            self.experiment.log_metrics(log_info, epoch=round)
            logger.info(f"Aggregated Model Val Acc Avg: {global_val_acc_avg:.4f}")

    def on_fit_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        # report last and best global model performance
        logger.info(
            f"Last Global Model Acc: {trainer.state.last_global_model_test_acc:.4f}"
        )
        logger.info(
            f"Best Global Model Acc: {trainer.state.best_global_model_test_acc:.4f}"
        )

        key0 = trainer.state.train_loop_mode + "_" + "last_global_acc"
        key1 = trainer.state.train_loop_mode + "_" + "best_global_acc"
        log_info = {
            key0: trainer.state.last_global_model_test_acc,
            key1: trainer.state.best_global_model_test_acc,
        }
        self.experiment.log_metrics(log_info)

        # save the best global model
        best_global_model_path = os.path.join(
            trainer.cfg.monitors.model_saving_dir,
            trainer.cfg.datasets.name,
            trainer.cfg.models.name,
            trainer.cfg.recipes.name,
            "best_global_model.pt",
        )
        torch.save(
            trainer.best_global_model.state_dict(),
            best_global_model_path,
        )

        # save the last global model
        # last_global_model_path = os.path.join(
        #     trainer.cfg.monitors.model_saving_dir, trainer.cfg.datasets.name, trainer.cfg.models.name, trainer.cfg.recipes.name,  "last_global_model.pt"
        # )
        # torch.save(trainer.global_model.state_dict(), last_global_model_path)

    def on_per_tuning_end(self, *args, **kwargs):
        trainer = kwargs["trainer"]
        # report last and best local model performance
        (
            last_local_test_acc_list,
            last_global_test_acc_list,
            last_global_test_acc_std_list,
            last_worst_client_test_acc_list,
            last_avg_test_metric_list,
            best_local_test_acc_list,
            best_global_test_acc_list,
            best_global_test_acc_std_list,
            best_worst_client_test_acc_list,
            best_avg_test_metric_list,
        ) = ([], [], [], [], [], [], [], [], [], [])
        header = []

        # note: the best here means the model with best local test acc
        for client in trainer.clients:
            logger.info(f"Client {client.idx}:")
            logger.info(f"Last Local Test Acc: {client.last_local_test_acc:.4f}")
            logger.info(f"Last Global Test Acc: {client.last_global_test_acc:.4f}")
            logger.info(
                f"Last Global Test Acc Std: {client.last_global_test_acc_std:.4f}"
            )
            logger.info(
                f"Last Worst Client Test Acc: {client.last_worst_client_test_acc:.4f}"
            )
            logger.info(f"Last Avg Test Metric: {client.last_avg_test_metric:.4f}")

            logger.info(f"Best Local Test Acc: {client.best_local_test_acc:.4f}")
            logger.info(f"Best Global Test Acc: {client.best_global_test_acc:.4f}")
            logger.info(
                f"Best Global Test Acc Std: {client.best_global_test_acc_std:.4f}"
            )
            logger.info(
                f"Best Worst Client Test Acc: {client.best_worst_client_test_acc:.4f}"
            )
            logger.info(f"Last Avg Test Metric: {client.best_avg_test_metric:.4f}")

            header.append(str(client.idx))
            last_local_test_acc_list.append(client.last_local_test_acc)
            last_global_test_acc_list.append(client.last_global_test_acc)
            last_global_test_acc_std_list.append(client.last_global_test_acc_std)
            last_worst_client_test_acc_list.append(client.last_worst_client_test_acc)
            last_avg_test_metric_list.append(client.last_avg_test_metric)

            best_local_test_acc_list.append(client.best_local_test_acc)
            best_global_test_acc_list.append(client.best_global_test_acc)
            best_global_test_acc_std_list.append(client.best_global_test_acc_std)
            best_worst_client_test_acc_list.append(client.best_worst_client_test_acc)
            best_avg_test_metric_list.append(client.best_avg_test_metric)

        log_table = [
            header,
            last_local_test_acc_list,
            last_global_test_acc_list,
            last_global_test_acc_std_list,
            last_worst_client_test_acc_list,
            last_avg_test_metric_list,
            best_local_test_acc_list,
            best_global_test_acc_list,
            best_global_test_acc_std_list,
            best_worst_client_test_acc_list,
            best_avg_test_metric_list,
        ]

        key = trainer.state.train_loop_mode + "_" + "local_eval.tsv"
        self.experiment.log_table(key, log_table)

        logger.info(
            f"Last Local Test Acc Client-Wise Avg: {np.mean(last_local_test_acc_list):.4f}"
        )
        logger.info(
            f"Last Global Test Acc Client-Wise Avg: {np.mean(last_global_test_acc_list):.4f}"
        )
        logger.info(
            f"Last Global Test Acc Std Client-Wise Avg: {np.mean(last_global_test_acc_std_list):.4f}"
        )
        logger.info(
            f"Last Worst Client Test Acc Client-Wise Avg: {np.mean(last_worst_client_test_acc_list):.4f}"
        )
        logger.info(
            f"Last Avg Test Metric Client-Wise Avg: {np.mean(last_avg_test_metric_list):.4f}"
        )

        logger.info(
            f"Best Local Test Acc Client-Wise Avg: {np.mean(best_local_test_acc_list):.4f}"
        )
        logger.info(
            f"Best Global Test Acc Client-Wise Avg: {np.mean(best_global_test_acc_list):.4f}"
        )
        logger.info(
            f"Best Global Test Acc Std Client-Wise Avg: {np.mean(best_global_test_acc_std_list):.4f}"
        )
        logger.info(
            f"Best Worst Client Test Acc Client-Wise Avg: {np.mean(best_worst_client_test_acc_list):.4f}"
        )
        logger.info(
            f"Best Avg Test Metric Client-Wise Avg: {np.mean(best_avg_test_metric_list):.4f}"
        )

        key0 = trainer.state.train_loop_mode + "_" + "last_local_test_acc_avg"
        key1 = trainer.state.train_loop_mode + "_" + "last_global_test_acc_avg"
        key2 = trainer.state.train_loop_mode + "_" + "last_global_test_acc_std_avg"
        key3 = trainer.state.train_loop_mode + "_" + "last_worst_client_test_acc_avg"
        key4 = trainer.state.train_loop_mode + "_" + "last_avg_test_metric_avg"

        key5 = trainer.state.train_loop_mode + "_" + "best_local_test_acc_avg"
        key6 = trainer.state.train_loop_mode + "_" + "best_global_test_acc_avg"
        key7 = trainer.state.train_loop_mode + "_" + "best_global_test_acc_std_avg"
        key8 = trainer.state.train_loop_mode + "_" + "best_worst_client_test_acc_avg"
        key9 = trainer.state.train_loop_mode + "_" + "best_avg_test_metric_avg"

        log_info = {
            key0: np.around(np.mean(last_local_test_acc_list), 4),
            key1: np.around(np.mean(last_global_test_acc_list), 4),
            key2: np.around(np.mean(last_global_test_acc_std_list), 4),
            key3: np.around(np.mean(last_worst_client_test_acc_list), 4),
            key4: np.around(np.mean(last_avg_test_metric_list), 4),
            key5: np.around(np.mean(best_local_test_acc_list), 4),
            key6: np.around(np.mean(best_global_test_acc_list), 4),
            key7: np.around(np.mean(best_global_test_acc_std_list), 4),
            key8: np.around(np.mean(best_worst_client_test_acc_list), 4),
            key9: np.around(np.mean(best_avg_test_metric_list), 4),
        }

        self.experiment.log_metrics(log_info)

        if trainer.cfg.models.save_models:
            # saving best local model
            for client_idx, client in enumerate(trainer.clients):
                best_local_model_path = os.path.join(
                    trainer.cfg.monitors.model_saving_dir,
                    trainer.cfg.datasets.name,
                    trainer.cfg.models.name,
                    trainer.cfg.recipes.name,
                    str(client_idx) + "_best_local_model.pt",
                )
                torch.save(
                    client.best_model.state_dict(),
                    best_local_model_path,
                )

    def on_train_loop_start(self, *args, **kwargs):
        logger.info("Starting training...")

    def on_train_epoch_start(self, *args, **kwargs):
        self.t0 = time.time()
        self.total_loss = 0.0
        self.correct_num = 0.0
        self.sample_num = 0.0
        self.step_num = 0.0

    def on_optim_zero_grad_start(self, *args, **kwargs):
        pass

    def on_optim_zero_grad_end(self, *args, **kwargs):
        pass

    def on_backward_start(self, *args, **kwargs):
        pass

    def on_backward_end(self, *args, **kwargs):
        pass

    def on_optim_step_end(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        loss = trainer.state.loss
        outputs = trainer.state.outputs
        labels = trainer.state.labels

        self.total_loss += loss

        if hasattr(trainer.cfg.recipes, "ssl"):
            pass
        else:
            pred = outputs.argmax(dim=1, keepdim=True)
            self.correct_num += pred.eq(labels.view_as(pred)).sum().item()

        self.sample_num += labels.size(0)
        self.step_num += 1

        key = "local_train_step_loss_with_model_" + str(client.idx)
        key = trainer.state.train_loop_mode + "_" + key
        self.experiment.log_metric(
            key,
            loss,
            epoch=client.current_epoch,
            step=client.current_step,
        )

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def on_train_epoch_end(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        elapsed_time = time.time() - self.t0
        logger.info(f"Training time per epoch: {elapsed_time:.2f} seconds")

        # monitoring threads for checking memory leaks
        logger.info(f"Active threads: {threading.active_count()}")

        train_acc = self.correct_num / self.sample_num
        total_loss = self.total_loss / self.step_num
        key0 = "local_train_acc_with_model_" + str(client.idx)
        key0 = trainer.state.train_loop_mode + "_" + key0
        key1 = "local_train_loss_with_model_" + str(client.idx)
        key1 = trainer.state.train_loop_mode + "_" + key1

        log_info = {
            key0: train_acc,
            key1: total_loss,
        }
        self.experiment.log_metrics(log_info, epoch=client.current_epoch)
        logger.info(
            f"Client {client.idx} Training Acc: {train_acc:.4f}, Loss: {total_loss:.4f}."
        )

    def on_train_val_end(self, *args, **kwargs) -> None:
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        epoch = client.current_epoch
        val_acc = trainer.state.val_acc
        key = "per_val_acc_local_on_dataset_" + str(client.idx)
        key = trainer.state.train_loop_mode + "_" + key
        self.per_local_val_acc_client_list.append(val_acc)
        self.experiment.log_metric(
            key,
            val_acc,
            epoch=epoch,
        )
        logger.info(
            f"Client {client.idx} Epoch {epoch} Local Performance: {val_acc:.4f}"
        )

    def on_train_test_end(self, *args, **kwargs):
        client = kwargs["client"]
        trainer = kwargs["trainer"]
        test_acc_list = trainer.state.test_acc_list
        epoch = client.current_epoch
        if len(test_acc_list) > 1:
            global_test_acc = 0.0
            for idx, test_acc in enumerate(test_acc_list):
                global_test_acc += test_acc
                if idx == client.idx:
                    local_test_acc = test_acc
                    self.per_local_test_acc_client_list.append(local_test_acc)
                    key = "per_test_acc_local_with_model_" + str(client.idx)
                    key = trainer.state.train_loop_mode + "_" + key
                    self.experiment.log_metric(
                        key,
                        local_test_acc,
                        epoch=epoch,
                    )
                    logger.info(
                        f"Client {client.idx} Epoch {epoch} Local Test Performance: {local_test_acc:.4f}"
                    )

            global_test_acc /= len(test_acc_list)
            self.per_global_test_acc_client_list.append(global_test_acc)

            key = "per_test_acc_global_with_model_" + str(client.idx)
            key = trainer.state.train_loop_mode + "_" + key
            self.experiment.log_metric(
                key,
                global_test_acc,
                epoch=epoch,
            )
            logger.info(
                f"Client {client.idx} Epoch {epoch} Global Test Performance: {global_test_acc:.4f}"
            )

    def on_train_loop_end(self, *args, **kwargs):
        pass

    def on_val_loop_start(self, *args, **kwargs) -> None:
        logger.info("Starting validation...")
        self.t0 = time.time()

        self.total_loss = 0.0
        self.correct_num = 0.0
        self.sample_num = 0.0
        self.step_num = 0.0

    def on_forward_start(self, *args, **kwargs):
        pass

    def on_forward_end(self, *args, **kwargs) -> None:
        trainer = kwargs["trainer"]
        loss = trainer.state.loss
        outputs = trainer.state.outputs
        labels = trainer.state.labels

        self.total_loss += loss
        pred = outputs.argmax(dim=1, keepdim=True)
        self.correct_num += pred.eq(labels.view_as(pred)).sum().item()
        self.sample_num += labels.size(0)
        self.step_num += 1

    def on_val_loop_end(self, *args, **kwargs) -> Tuple[float, float]:
        trainer = kwargs["trainer"]
        dataset_client_idx = trainer.state.dataset_client_idx
        model_client_idx = trainer.state.model_client_idx
        global_eval = trainer.state.global_eval
        epoch = trainer.state.epoch

        elapsed_time = time.time() - self.t0
        logger.info(f"Validation time: {elapsed_time:.2f} seconds")

        val_loss = self.total_loss / self.step_num
        val_acc = self.correct_num / self.sample_num
        if global_eval:
            logger.info(
                f"Global Val Acc on Dataset {dataset_client_idx}: {val_acc:.4f}"
            )
            key0 = "global_val_acc_on_dataset" + str(dataset_client_idx)
            key0 = trainer.state.train_loop_mode + "_" + key0
            key1 = "global_val_loss_on_dataset" + str(dataset_client_idx)
            key1 = trainer.state.train_loop_mode + "_" + key1

            log_info = {
                key0: val_acc,
                key1: val_loss,
            }
            self.experiment.log_metrics(log_info, epoch=epoch)
        else:
            # here only logging local model local dataset metrics
            if dataset_client_idx == model_client_idx:
                logger.info(
                    f"Local Val Acc on Dataset {dataset_client_idx}: {val_acc:.4f}"
                )
                key0 = "local_val_acc_on_dataset" + str(dataset_client_idx)
                key0 = trainer.state.train_loop_mode + "_" + key0
                key1 = "local_val_loss_on_dataset" + str(dataset_client_idx)
                key1 = trainer.state.train_loop_mode + "_" + key1

                log_info = {
                    key0: val_acc,
                    key1: val_loss,
                }
                self.experiment.log_metrics(log_info, epoch=epoch)
        return val_acc, val_loss
