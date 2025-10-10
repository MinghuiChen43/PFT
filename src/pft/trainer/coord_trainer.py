import os
import time
import threading
import random
import numpy as np
import statistics

# should import torch after comet_ml
import torch
import torchvision

from torch.amp import autocast
from copy import deepcopy
from tqdm.auto import tqdm
from torchvision.utils import make_grid, save_image
from matplotlib import pyplot as plt
import torch.profiler

# from typing import Any, cast, Iterable, List, Literal, Optional, Tuple, Union
from typing import Tuple, Union, Callable, List

from pft.models.prefix_tuning_model_wrapper import PrefixTuningModel
from pft.models.basic_simplex import BasicSimplex
from pft.callbacks.callback_base import Callback
from pft.trainer.client import Client

from omegaconf import OmegaConf, DictConfig

from loguru import logger

from pft.utils.ffcv_loader_wrapper import FFCVClosingIterable
from torch.optim import SGD, AdamW

from copy import deepcopy


"""
TODO List:

# Highest Priority
    - Check All Implemented Algorithms
    - Check local superior soups
    - Add CL baselines
    - Add DG baselines
    - Add SF-DA baselines

# Logic Testing:
    - None

# Code Elegance:
    - Groupping callbacks list

# Logger:
    - None

# Acceleration:
    - (TBD) Support DDP

# General Function:
    - None

# Algorithms:
    ## Extended Training and Evaluation
        - None

    ## General FL Function
        - None

    ## Common FL Method
        - Support FedDyn (to be checked)
        - Support Local Superior Soup (to be checked)
        - Support FedSWA (SWA, SWAD, model soups, DiWA)

    ## PFL Method
        - Support FedFomo (to be checked)
        - Support FedRod
        - Support PGFed

# Dataset (cross-silo federated learning)
    - (finished) Digit5 (5 clients, 215k)
    - (finished) DomainNet (Tiny 10%, top 10 class, 6 domains, 60k)
    - (finished) Camelyon17 (Tiny 2%, 5 clients, 9.2k)
    - (finished) CIFAR-10-C (50 corruptions: 19 + 30 + Rain, 60k)
    - (finished) CIFAR-100-C
    - (finished) Tiny-ImageNet-C (50 corruptions, 100k)

# Model
    - VL foundation model: CLIP
"""

# temporary put here for visulize client's images
def sample_and_visualize_images(clients):
    images = []
    num_clients = len(clients)
    
    target_num_images = 20
    
    client_index = 0
    while len(images) < target_num_images:
        # Sample one image from the current client's data loader
        for image_batch, _ in clients[client_index].train_loader:
            images.append(image_batch[0].cpu())  # Take the first image of the batch
            break  # We only need one batch from each loader
        
        client_index = (client_index + 1) % num_clients  # Move to the next client, wrap around if needed

    # Convert list of images to a single tensor for visualization
    images_tensor = torch.stack(images)
    
    # Determine the number of rows for the grid (trying to be as square as possible)
    num_images = len(images)
    grid_size = int(num_images ** 0.5) + (num_images % int(num_images ** 0.5) > 0)
    # save_image(images_tensor, "./celeba.png", nrow=5, padding=0, normalize=True)

# store dynamically-changing state info in fitting process
class State(object):
    def __init__(self) -> None:
        self.round = 0
        self.epoch = 0

        self.train_loop_mode = None

        self.acc_list = None
        self.val_acc_list = None
        self.test_acc_list = None
        self.loss_list = None

        self.last_global_model_test_acc = None
        self.best_global_model_test_acc = None

        self.inputs = None
        self.labels = None
        self.rep = None
        self.outputs = None
        self.loss = None

        self.dataset_client_idx = 0
        self.model_client_idx = 0
        self.global_eval = None


# Federated Trainer
class CoordTrainer(object):
    def __init__(
        self, cfg: DictConfig, algorithms: List[Callback], monitor: Callback
    ) -> None:
        logger.info("Init FedTrainer...")
        self.cfg = cfg

        self.monitor = monitor
        self.algorithms = algorithms

        torch.manual_seed(cfg.recipes.seed)

        self.num_clients = cfg.fed.num_clients
        self.comm_rounds = cfg.fed.comm_rounds

        self.local_val_frequency = cfg.monitors.local_val_frequency
        self.checkpoint_frequency = cfg.monitors.checkpoint_frequency

        self.device = cfg.models.device
        self.amp = cfg.models.amp

        if cfg.recipes.loss_fn == "cross_entropy":
            self.loss_fn = torch.nn.CrossEntropyLoss(
                label_smoothing=cfg.recipes.label_smoothing
            )
        else:
            raise ValueError("Not supported loss function.")

        self.local_epochs = cfg.recipes.local_epochs

        # Local client configuration
        logger.info("Init Clients...")
        self.clients = []

        for idx in range(self.num_clients):
            client = Client(cfg, idx)
            self.clients.append(client)

        # Visualization
        # sample_and_visualize_images(self.clients)
        
        # init client sampling idx
        self.client_sampling_ratio = cfg.fed.client_sampling_ratio
        self.client_sampling_idx = np.random.choice(
            range(self.num_clients),
            int(self.num_clients * self.client_sampling_ratio),
            replace=False,
        )
        self.selected_clients = [self.clients[i] for i in self.client_sampling_idx]

        self.global_state_dict = deepcopy(self.clients[0].model.state_dict())

        self.global_model = deepcopy(self.clients[0].model)
        self.best_global_model = deepcopy(self.global_model)
        self.best_global_acc = 0.0
        self.last_global_acc = 0.0

        self.skip_aggregate_flag = False

        # temporally record dynamically changing attributes
        self.state = State()

        self.personalized_tuning_epochs = cfg.recipes.personalized_tuning_epochs
        self.skip_init_per_tuning = False

    def client_sampling(self) -> None:
        self.client_sampling_idx = np.random.choice(
            range(self.num_clients),
            int(self.num_clients * self.client_sampling_ratio),
            replace=False,
        )
        self.selected_clients = [self.clients[i] for i in self.client_sampling_idx]

    def aggregate(self) -> None:
        self.global_state_dict = self.global_model.state_dict()

        # zeroing
        for key in self.global_state_dict:
            self.global_state_dict[key] = 0.0

        # normal FL aggregation
        for client in self.selected_clients:
            # uploading local client models
            state_dict = deepcopy(client.model.state_dict())

            for key in self.global_state_dict:
                self.global_state_dict[key] += client.weighting * state_dict[key]

        self.global_model.load_state_dict(self.global_state_dict)

    def aggregate_val(self):
        # validation set
        acc_list, loss_list = [], []
        for d_idx in self.client_sampling_idx:
            # global val using round as epoch in log metrics
            val_acc, val_loss = self.val_loop(
                dataset_client_idx=d_idx,
                global_eval=True,
                epoch=self.state.round,
            )
            client = self.clients[d_idx]

            if val_acc > client.best_global_model_local_val_acc:
                client.best_global_model_local_val_acc = val_acc

            acc_list.append(val_acc)
            loss_list.append(val_loss)

        # best global model selection
        global_acc_avg = sum(acc_list) / len(acc_list)
        self.last_global_acc = global_acc_avg
        if global_acc_avg > self.best_global_acc:
            self.best_global_acc = global_acc_avg
            self.best_global_model = deepcopy(self.global_model)
        self.state.acc_list = acc_list
        self.state.loss_list = loss_list

    def download_model(self, client: Client) -> None:
        # download model state dict from server
        self.global_state_dict = self.global_model.state_dict()
        state_dict = deepcopy(self.global_state_dict)
        client.model.load_state_dict(state_dict)

    def personalized_tuning(self) -> None:
        # EVENT: on_fit_start
        if self.cfg.fed.mode == "PFT":
            for algo in self.algorithms:
                algo.on_fit_start(trainer=self)
        # specify the comet log_metric key
        self.state.train_loop_mode = "personalized_tuning"

        # add per_tuning_start
        for algo in self.algorithms:
            algo.on_per_tuning_start(trainer=self)

        # load trained global model for downloading
        best_global_model_path = os.path.join(
            self.cfg.monitors.model_saving_dir,
            self.cfg.datasets.name,
            self.cfg.models.name,
            self.cfg.recipes.base_fed_algo,
            "best_global_model.pt",
        )

        if os.path.exists(best_global_model_path):
            logger.info("Loading the best trained global model...")
            state_dict = torch.load(best_global_model_path)
            self.best_global_model.load_state_dict(state_dict)
            self.global_model.load_state_dict(state_dict)
            self.global_state_dict = self.global_model.state_dict()
        else:
            logger.info(best_global_model_path)
            logger.info("Using random initialization...")
            raise RuntimeError("We expect to initialize the model from pretrained FL")
        
        if hasattr(self.cfg.models, "peft"):
            if self.cfg.models.peft.name == "adapter":
                from pft.models.vit_adapter import ViT_Adapter
                for client in self.clients:
                    client.model = ViT_Adapter(client.model, num_classes=self.cfg.models.num_classes)
                    for name, param in client.model.named_parameters():
                        if "adapter" not in name:
                            param.requires_grad = False
                    # client.optimizer.param_groups = [{'params': client.model.parameters()}]
                    client.optimizer = torch.optim.Adam(client.model.parameters(), lr=0.0001)
                self.global_model = ViT_Adapter(self.global_model, num_classes=self.cfg.models.num_classes)
                self.best_global_model = ViT_Adapter(self.best_global_model, num_classes=self.cfg.models.num_classes)
                self.global_state_dict = self.global_model.state_dict()

        for client in self.clients:
            # re-initialize client training statistics
            client.current_epoch = 0
            client.current_step = 0
            client.best_local_val_acc = 0.0
            client.best_global_val_acc = 0.0
            client.last_local_val_acc = 0.0
            client.best_local_val_acc = 0.0
            self.pt_epoch = self.personalized_tuning_epochs * self.local_epochs

            # personalized tuning based on the best global model
            logger.info("Personalized tuning best global model...")
            self.download_model(client)

            client.best_model = deepcopy(client.model)

            for algo in self.algorithms:
                algo.on_download_model_end(client=client, trainer=self)

            if not self.skip_init_per_tuning:
                self.train_loop(
                    client,
                    local_epochs=self.pt_epoch,
                )

            # EVENT: (new) on_outer_train_loop_end
            self.monitor.on_outer_train_loop_end(client=client, trainer=self)
            for algo in self.algorithms:
                algo.on_outer_train_loop_end(client=client, trainer=self)

        # EVENT: on_per_tuning_end
        for algo in self.algorithms:
            algo.on_per_tuning_end(trainer=self)
        self.monitor.on_per_tuning_end(trainer=self)

    def fed_fit_test(self) -> None:
        # testing last and best global model
        last_global_model_test_acc_list = []
        for idx in range(self.num_clients):
            test_acc, _ = self.val_loop(
                dataset_client_idx=idx,
                global_eval=True,
                mode="test",
            )
            last_global_model_test_acc_list.append(test_acc)
        self.state.last_global_model_test_acc = sum(
            last_global_model_test_acc_list
        ) / len(last_global_model_test_acc_list)

        best_global_model_test_acc_list = []
        for idx in range(self.num_clients):
            test_acc, _ = self.val_loop(
                dataset_client_idx=idx,
                global_eval=True,
                given_model=self.best_global_model,
                mode="test",
            )
            best_global_model_test_acc_list.append(test_acc)
        self.state.best_global_model_test_acc = sum(
            best_global_model_test_acc_list
        ) / len(best_global_model_test_acc_list)

    def fed_fit(self) -> None:
        # specify the comet log_metric key
        self.state.train_loop_mode = "federated_learning"

        # EVENT: on_fit_start
        for algo in self.algorithms:
            algo.on_fit_start(trainer=self)

        for round in range(self.comm_rounds):
            # EVENT: on_comm_round_start
            self.state.round = round
            self.monitor.on_comm_round_start(trainer=self)
            for algo in self.algorithms:
                algo.on_comm_round_start(trainer=self)

            if self.client_sampling_ratio < 1.0:
                self.client_sampling()

            for client in self.selected_clients:
                # EVENT: on_download_model_start
                self.monitor.on_download_model_start(client=client, trainer=self)
                for algo in self.algorithms:
                    algo.on_download_model_start(client=client, trainer=self)

                if not client.skip_download_model_flag:
                    self.download_model(client)
                # EVENT: on_download_model_end

                for algo in self.algorithms:
                    algo.on_download_model_end(client=client, trainer=self)

                if not self.skip_init_per_tuning:
                    self.train_loop(client)

                # EVENT: (new) on_outer_train_loop_end
                self.monitor.on_outer_train_loop_end(client=client, trainer=self)
                for algo in self.algorithms:
                    algo.on_outer_train_loop_end(client=client, trainer=self)

            # EVENT: on_aggregate_start
            self.monitor.on_aggregate_start(trainer=self)
            for algo in self.algorithms:
                algo.on_aggregate_start(trainer=self)

            if not self.skip_aggregate_flag:
                self.aggregate()

            # EVENT: on_aggregate_end
            self.aggregate_val()

            # EVENT: on_aggregate_val_end
            self.monitor.on_aggregate_val_end(trainer=self)

        # EVENT: (new) fit_test_start
        self.fed_fit_test()

        # EVENT: on_fit_end
        for algo in self.algorithms:
            algo.on_fit_end(trainer=self)
        self.monitor.on_fit_end(trainer=self)

    def train_val(self, client: Client) -> None:
        val_acc, val_loss = self.val_loop(
            dataset_client_idx=client.idx,
            model_client_idx=client.idx,
            epoch=client.current_epoch,
        )
        self.state.val_acc = val_acc
        self.state.val_loss = val_loss

        if self.cfg.monitors.track_feat_diff:
            client.cal_feat_diff(self.global_model)

        # store best local val acc model (exclude soup-based methods)
        client.last_local_val_acc = val_acc
        if val_acc > client.best_local_val_acc:
            client.best_local_val_acc = val_acc
            client.best_model = deepcopy(client.model)

    def train_test(self, client: Client):
        test_acc_list = []
        min_test_acc = None
        min_test_id = None

        for idx in range(self.num_clients):
            test_acc, _ = self.val_loop(
                dataset_client_idx=idx,
                model_client_idx=client.idx,
                epoch=client.current_epoch,
                mode="test",
            )
            test_acc_list.append(test_acc)

            if idx == client.idx:
                local_test_acc = test_acc
                client.last_local_test_acc = test_acc

            else:
                if min_test_acc is None:
                    min_test_acc = test_acc
                    min_test_id = idx
                else:
                    if test_acc < min_test_acc:
                        min_test_acc = test_acc
                        min_test_id = idx

        global_test_acc = sum(test_acc_list) / len(test_acc_list)
        global_test_acc_std = statistics.stdev(test_acc_list)

        worst_client_test_acc = min_test_acc

        client.last_global_test_acc = global_test_acc
        client.last_global_test_acc_std = global_test_acc_std
        client.last_worst_client_test_acc = worst_client_test_acc

        client.last_worst_client_id = min_test_id

        avg_test_metric = (local_test_acc + global_test_acc + worst_client_test_acc) / 3
        client.last_avg_test_metric = avg_test_metric

        if not hasattr(client, "best_avg_test_metric"):
            client.best_avg_test_metric = avg_test_metric

            client.best_local_test_acc = local_test_acc
            client.best_global_test_acc = global_test_acc
            client.best_global_test_acc_std = global_test_acc_std
            client.best_worst_client_test_acc = worst_client_test_acc

            client.best_worst_client_id = min_test_id
        else:
            if avg_test_metric > client.best_avg_test_metric:
                client.best_avg_test_metric = avg_test_metric

                client.best_local_test_acc = local_test_acc
                client.best_global_test_acc = global_test_acc
                client.best_global_test_acc_std = global_test_acc_std
                client.best_worst_client_test_acc = worst_client_test_acc

                client.best_worst_client_id = min_test_id

        self.state.test_acc_list = test_acc_list
    
    # TODO: make profiler in config
    def train_loop(
        self,
        client: Client,
        local_epochs: int = 0,
        profiler: bool = False,
    ) -> None:
        if profiler:
            flops = 0
        # EVENT: on_train_loop_start
        self.monitor.on_train_loop_start()
        for algo in self.algorithms:
            algo.on_train_loop_start(trainer=self, client=client)

        client.model.train()

        train_loader = client.train_loader

        # if not specified, set it as trainer attribute: local_epochs
        if local_epochs == 0:
            local_epochs = self.local_epochs

        for i in range(local_epochs):
            # EVENT: on_train_epoch_start
            self.monitor.on_train_epoch_start()
            for algo in self.algorithms:
                algo.on_train_epoch_start(trainer=self)

            if self.cfg.datasets.format == "beton":
                it = iter(train_loader)
                # it = FFCVClosingIterable(train_loader)
            else:
                it = iter(train_loader)

            iterable = tqdm(
                it,
                total=len(train_loader),
                desc=f"Client {client.idx} Epoch {client.current_epoch}",
                bar_format="\033[1m\033[94m{l_bar}{bar:50}\033[0m{r_bar}",
                unit="batches",
                unit_scale=True,
            )

            for batch in iterable:

                if "WILDS_" in self.cfg.datasets.name:
                    inputs, labels, _ = batch
                else:
                    inputs, labels = batch
                self.state.inputs = inputs
                self.state.labels = labels

                # EVENT: on_optim_zero_grad_start
                client.optimizer.zero_grad()
                # EVENT: on_optim_zero_grad_end

                # Note: using ffcv dataloader, no need to explicitly move to device
                if self.cfg.datasets.format != "beton":
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                client.model.to(self.device)

                # Normal FL training scenario
                if self.amp:
                    with autocast("cuda"):
                        if hasattr(self.cfg.recipes, "ssl") and self.state.train_loop_mode == "federated_learning":
                            self.state.loss = client.model.ssl_encoder(inputs)
                        else:
                            # forward and loss_fn for most FL frameworks
                            self.state.outputs = client.model(inputs)
                            self.state.loss = self.loss_fn(self.state.outputs, labels)

                    # EVENT: on_backward_start
                    for algo in self.algorithms:
                        algo.on_backward_start(client=client, trainer=self)

                    client.scaler.scale(self.state.loss).backward()

                    # EVENT: on_backward_end
                    for algo in self.algorithms:
                        algo.on_backward_end(client=client, trainer=self)

                    if not client.skip_optimizer_step_flag:
                        client.scaler.step(client.optimizer)
                        client.scaler.update()

                else:
                    if profiler:
                        with torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=True,
                            profile_memory=True,
                            with_stack=False,
                            with_flops=True
                        ) as prof:
                            self.state.outputs = client.model(inputs)
                            self.state.loss = self.loss_fn(self.state.outputs, labels)
                            # EVENT: on_backward_start
                            self.state.inputs = inputs
                            self.state.labels = labels
                            for algo in self.algorithms:
                                algo.on_backward_start(client=client, trainer=self)
                            self.state.loss.backward()
                            # EVENT: on_backward_end
                            for algo in self.algorithms:
                                algo.on_backward_end(client=client, trainer=self)

                            if not client.skip_optimizer_step_flag:
                                client.optimizer.step()

                            torch.cuda.synchronize()

                        flops += sum(evt.flops for evt in prof.key_averages() if evt.flops is not None)
                    else:
                        self.state.outputs = client.model(inputs)
                        self.state.loss = self.loss_fn(self.state.outputs, labels)
                        # EVENT: on_backward_start
                        self.state.inputs = inputs
                        self.state.labels = labels
                        for algo in self.algorithms:
                            algo.on_backward_start(client=client, trainer=self)
                        self.state.loss.backward()
                        # EVENT: on_backward_end
                        for algo in self.algorithms:
                            algo.on_backward_end(client=client, trainer=self)

                        if not client.skip_optimizer_step_flag:
                            client.optimizer.step()

                # EVENT: on_optim_step_end
                self.state.labels = labels
                for algo in self.algorithms:
                    algo.on_optim_step_end(client=client, trainer=self, local_epoch=i)
                self.monitor.on_optim_step_end(client=client, trainer=self)

                if client.lr_scheduler is not None:
                    client.lr_scheduler.step()

                # EVENT: on_train_batch_end
                client.current_step += 1

            # EVENT: on_train_epoch_end
            for algo in self.algorithms:
                algo.on_train_epoch_end(client=client, trainer=self)

            self.monitor.on_train_epoch_end(client=client, trainer=self)

            if (client.current_epoch + 1) % self.local_val_frequency == 0:
                # train_val
                self.train_val(client)

                # EVENT: on_train_val_end
                self.monitor.on_train_val_end(client=client, trainer=self)

            if (
                self.state.train_loop_mode == "personalized_tuning"
                and (client.current_epoch + 1)
                % (self.local_val_frequency * self.local_epochs)
                == 0
            ):
                # train_test
                self.train_test(client)

                # EVENT: (new) on_train_test_end
                self.monitor.on_train_test_end(client=client, trainer=self)

            client.current_epoch += 1

        # EVENT: on_train_loop_end
        for algo in self.algorithms:
            algo.on_train_loop_end(client=client, trainer=self)
        
        if profiler:
            logger.info(f"On training loop finish, train loader length: {len(train_loader)}, FLOPS: {flops}")
        client.model.to("cpu")

    @torch.no_grad()
    def val_loop(
        self,
        dataset_client_idx: int,
        model_client_idx: int = -1,
        global_eval: bool = False,
        given_model: torch.nn.Module = None,
        epoch: int = 0,
        # val mode for model selection and hyper-parameter tuning, test mode for reporting generalization results
        mode: str = "val",
    ) -> Tuple[float, float]:
        # EVENT: on_val_loop_start
        for algo in self.algorithms:
            algo.on_val_loop_start(trainer=self)
        self.monitor.on_val_loop_start()

        if mode == "val":
            mode_str = "Validation"
        elif mode == "test":
            mode_str = "Testing"
        else:
            raise ValueError("Not supported validation type.")

        if given_model is not None:
            model = given_model
            desc = f"{mode_str} on Dataset {dataset_client_idx} with a Given Model"
        else:
            if global_eval:
                model = self.global_model
                desc = f"{mode_str} on Dataset {dataset_client_idx} with Global Model"
            else:
                model = self.clients[model_client_idx].model
                desc = f"{mode_str} on Dataset {dataset_client_idx} with Client Model {model_client_idx}"

        model = model.eval()
        model.to(self.device)

        if mode == "val":
            val_loader = self.clients[dataset_client_idx].val_loader
        elif mode == "test":
            val_loader = self.clients[dataset_client_idx].test_loader
        else:
            raise ValueError(
                "Wrong val_loop mode argument. It should be val (by default) or test."
            )

        if self.cfg.datasets.format == "beton":
            it = iter(val_loader)
            # it = FFCVClosingIterable(val_loader)
        else:
            it = iter(val_loader)

        iterable = tqdm(
            it,
            total=len(val_loader),
            desc=desc,
            bar_format="\033[1m\033[94m{l_bar}{bar:50}\033[0m{r_bar}",
            unit="batches",
            unit_scale=True,
        )

        for batch in iterable:

            if "WILDS_" in self.cfg.datasets.name:
                inputs, labels, _ = batch
            else:
                inputs, labels = batch

            if self.cfg.datasets.format != "beton":
                inputs, labels = inputs.to(self.device), labels.to(self.device)

            # EVENT: on_forward_start
            if self.amp:
                with autocast("cuda"):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)

            # if labels.numel() == 1:
            #     labels = labels.unsqueeze(0)

            loss = self.loss_fn(outputs, labels)

            # EVENT: on_forward_end
            self.state.loss = loss.detach().cpu()
            self.state.outputs = outputs.detach().cpu()
            self.state.labels = labels.detach().cpu()
            self.monitor.on_forward_end(trainer=self)

        # EVENT: on_val_loop_end
        self.state.dataset_client_idx = dataset_client_idx
        self.state.model_client_idx = model_client_idx
        self.state.global_eval = global_eval
        self.state.epoch = epoch
        for algo in self.algorithms:
            algo.on_val_loop_end(trainer=self)
        val_acc, val_loss = self.monitor.on_val_loop_end(trainer=self)

        model.train()
        model.to("cpu")

        return val_acc, val_loss
