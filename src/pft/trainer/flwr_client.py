# client.py

import torch
import numpy as np
from typing import List, Tuple, Dict, Callable
from copy import deepcopy
from omegaconf import DictConfig
from torch.optim.lr_scheduler import OneCycleLR
from torch.nn import CrossEntropyLoss
from torch.optim import SGD, AdamW
from torch.cuda.amp import GradScaler
from torch.amp import autocast

from pft.datasets.client_dataloader import get_client_loader
from pft.models.basic_model import get_model_arch

from opacus import PrivacyEngine
from pft.utils.ffcv_loader_wrapper import FFCVClosingIterable
from pft.utils.fedoptimizer import (
    FedNovaOptimizer,
    PerturbedGradientDescent,
    SCAFFOLDOptimizer,
    pFedMeOptimizer,
)

from loguru import logger

from utils.result_utils import trainable_params
from utils.similarity_metric_utils import (
    compute_kl_divergence,
    compute_euclidean_distance,
    compute_cosine_similarity,
    compute_cka,
)

import flwr as fl  # Import Flower
import tqdm
from tqdm.auto import tqdm
from pft.callbacks.comet_logger import CometLogger
from pft.callbacks.fedsoup import FedSoup
from pft.callbacks.fednova import FedNova
from pft.callbacks.fedprox import FedProx
from pft.callbacks.ditto import Ditto
from pft.callbacks.scaffold import Scaffold
from pft.callbacks.moon import Moon
from pft.callbacks.fedrep import FedRep
from pft.callbacks.fedbabu import FedBABU
from pft.callbacks.per_fedavg import PerFedAvg
from pft.callbacks.local_superior_soup import LocalSuperiorSoup
from pft.callbacks.apfl import APFL
from pft.callbacks.fedbn import FedBN
from pft.callbacks.pfedme import pFedMe
from pft.callbacks.feddyn import FedDyn
from pft.callbacks.fedfomo import FedFomo
from pft.callbacks.fedrod import FedRod
from pft.callbacks.pgfed import PGFed
from pft.callbacks.ewc import EWC
from pft.callbacks.fedcbt import FedCBT
from pft.callbacks.fedst import FedST
from pft.callbacks.lpft import LPFT
from pft.callbacks.btft import BTFT

def algo_factory(cfg: DictConfig, algo_name: str) -> Callable:
    # Dictionary mapping algorithm names to their respective classes/functions
    algo_map = {
        "fedsoup": FedSoup,
        "fednova": FedNova,
        "fedprox": FedProx,
        "ditto": Ditto,
        "scaffold": Scaffold,
        "moon": Moon,
        "fedrep": FedRep,
        "fedbabu": FedBABU,
        "per_fedavg": PerFedAvg,
        "local_superior_soup": LocalSuperiorSoup,
        "apfl": APFL,
        "fedbn": FedBN,
        "feddyn": FedDyn,
        "fedfomo": FedFomo,
        "fedrod": FedRod,
        "pgfed": PGFed,
        "pfedme": pFedMe,
        "ewc": EWC,
        "fedcbt": FedCBT,
        "fedst": FedST,
        "lpft": LPFT,
        "btft": BTFT,
    }

    # Special cases for AMP (Automatic Mixed Precision) support
    if algo_name in {"scaffold", "pfedme"} and cfg.models.amp:
        raise ValueError(f"Current implementation of {algo_name} does not support AMP.")

    # Retrieve the algorithm class/function or raise an error if unsupported
    try:
        return algo_map[algo_name](cfg)
    except KeyError:
        raise ValueError(f"Not supported algorithm: {algo_name}")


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

        self.val_acc = 0

class Client:
    def __init__(self, cfg: DictConfig, idx: int) -> None:
        self.cfg = cfg
        self.idx = idx
        self.current_step = 0
        self.current_epoch = 0
        self.local_model_soup_enabled = False

        if hasattr(self.cfg.recipes, "ssl"):
            self.train_loader = get_client_loader(cfg, idx, type="ssl_train")
        else:
            self.train_loader = get_client_loader(cfg, idx, type="train")

        self.val_loader = get_client_loader(cfg, idx, type="val")
        self.test_loader = get_client_loader(cfg, idx, type="test")

        # model parameters
        self.model = get_model_arch(cfg)

        self.best_model = deepcopy(self.model)

        self.best_global_model = None

        self.best_local_val_acc = 0.0
        self.best_global_val_acc = 0.0
        self.last_local_val_acc = 0.0
        self.best_local_val_acc = 0.0

        self.best_local_test_acc = 0.0
        self.best_global_test_acc = 0.0
        self.last_local_test_acc = 0.0
        self.best_local_test_acc = 0.0

        # used for fedsoup series
        self.best_global_model_local_val_acc = 0.0

        # used for storing feature difference
        self.feat_diff_list = []

        self.monitor = CometLogger(cfg)

        # set up algorithm configuration
        algorithms = []
        for algo_name in cfg.recipes.algorithms.callback_list:
            algorithms.append(algo_factory(cfg, algo_name))
        self.algorithms = algorithms

        self.local_epochs = cfg.recipes.local_epochs
        self.amp = cfg.models.amp
        # temporally record dynamically changing attributes
        self.state = State()
        # tmp hard coding
        self.state.train_loop_mode = "federated_learning"
        self.local_val_frequency = cfg.monitors.local_val_frequency

        # optimizer
        if cfg.recipes.name == "fednova":
            if cfg.recipes.optim.name != "SGD":
                raise ValueError(
                    "FedNova Not Supported for {}".format(cfg.recipes.optim.name)
                )

            self.optimizer = FedNovaOptimizer(
                trainable_params(self.model),
                ratio=torch.FloatTensor([1 / cfg.fed.num_clients]),
                gmf=0,
                lr=cfg.recipes.optim.lr,
                momentum=cfg.recipes.optim.momentum,
                weight_decay=cfg.recipes.optim.weight_decay,
            )
        elif cfg.recipes.name == "scaffold":
            if cfg.recipes.optim.name != "scaffold":
                raise ValueError(
                    "Scaffold Not Supported for {}".format(cfg.recipes.optim.name)
                )
            assert (
                cfg.fed.client_weightings == "uniform"
            )  # only support uniform currently
            self.optimizer = SCAFFOLDOptimizer(
                trainable_params(self.model),
                lr=cfg.recipes.optim.lr,
            )

            self.client_c = []
            for param in self.model.parameters():
                self.client_c.append(torch.zeros_like(param))
            self.global_c = None
            self.global_model = None

        elif cfg.recipes.name == "pfedme":
            self.optimizer = pFedMeOptimizer(
                trainable_params(self.model),
                cfg.recipes.algorithms.pfedme.pers_lr,
                cfg.recipes.algorithms.pfedme.lamda,
                cfg.recipes.algorithms.pfedme.mu,
            )

        else:
            if cfg.recipes.optim.name == "SGD":
                self.optimizer = SGD(
                    trainable_params(self.model),
                    lr=cfg.recipes.optim.lr,
                    momentum=cfg.recipes.optim.momentum,
                    weight_decay=cfg.recipes.optim.weight_decay,
                )
            elif cfg.recipes.optim.name == "Adam":
                self.optimizer = AdamW(
                    trainable_params(self.model),
                    lr=cfg.recipes.optim.lr,
                    weight_decay=cfg.recipes.optim.weight_decay,
                )
            else:
                raise ValueError("Not supported optimizer.")

        if cfg.models.amp:
            self.scaler = GradScaler(init_scale=2.**16)
        else:
            self.scaler = None

        # learning rate scheduler
        if cfg.recipes.lr_scheduler.enabled:
            if cfg.recipes.lr_scheduler.name == "one_cycle":
                self.lr_scheduler = OneCycleLR(
                    self.optimizer,
                    max_lr=cfg.recipes.optim.lr,
                    anneal_strategy=cfg.recipes.lr_scheduler.anneal_strategy,
                    steps_per_epoch=len(self.train_loader),
                    epochs=cfg.fed.comm_rounds * cfg.recipes.local_epochs,
                )
            else:
                raise ValueError("Not supported learning rate scheduler.")
        else:
            self.lr_scheduler = None

        if hasattr(cfg.fed, "client_weightings"):
            # currently only support uniform client weightings
            raise ValueError("Not supported client weightings.")
        else:
            # default uniform
            self.weighting = 1.0 / int(
                cfg.fed.num_clients * cfg.fed.client_sampling_ratio
            )

        if cfg.recipes.dp.enabled:
            if cfg.datasets.format == "beton":
                raise ValueError("Opacus DP do not support FFCV dataloader.")
            privacy_engine = PrivacyEngine()
            self.model, self.optimizer, self.train_loader = privacy_engine.make_private(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=self.train_loader,
                noise_multiplier=cfg.recipes.dp.noise_multiplier,
                max_grad_norm=cfg.recipes.dp.max_grad_norm,
            )

        self.device = cfg.models.device
        if cfg.recipes.loss_fn == "cross_entropy":
            self.loss_fn = CrossEntropyLoss(label_smoothing=cfg.recipes.label_smoothing)
        else:
            raise ValueError("Not supported loss function.")
        self.masking_used_step = len(self.train_loader)

        self.skip_download_model_flag = False
        self.skip_optimizer_step_flag = False

    # Existing methods remain unchanged

    def get_parameters(self) -> List[torch.Tensor]:
        """
        Returns model parameters as a list of torch.Tensor.
        """
        return [param.clone().detach() for param in self.model.parameters()]
    
    def set_parameters(self, parameters: List[torch.Tensor]):
        """
        Sets the model parameters from a list of torch.Tensor.
        """
        for param, new_param in zip(self.model.parameters(), parameters):
            param.data = new_param.clone().detach()
    
    def train(self, config: Dict) -> Tuple[List[torch.Tensor], int, Dict]:
        """
        Performs local training and returns updated parameters.
        """
        logger.info(f"Client {self.idx}: Starting training.")
        self.train_loop()
        updated_parameters = self.get_parameters()
        num_examples = len(self.train_loader.dataset)
        logger.info(f"Client {self.idx}: Training completed.")
        return updated_parameters, num_examples, {}
    
    def evaluate_model(self, config: Dict) -> Tuple[float, int, Dict]:
        """
        Performs evaluation on local data and returns loss and accuracy.
        """
        logger.info(f"Client {self.idx}: Starting evaluation.")
        val_acc, val_loss = self.val_loop()
        num_examples = len(self.val_loader.dataset)
        logger.info(f"Client {self.idx}: Evaluation completed with accuracy: {val_acc}, loss: {val_loss}.")
        return float(val_loss), num_examples, {"accuracy": float(val_acc)}

    def train_loop(
        self
    ) -> None:
        # EVENT: on_train_loop_start
        self.monitor.on_train_loop_start()
        for algo in self.algorithms:
            algo.on_train_loop_start(trainer=self)

        self.model.train()

        train_loader = self.train_loader

        # if not specified, set it as trainer attribute: local_epochs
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
                it = train_loader
            
            iterable = tqdm(
                it,
                total=len(train_loader),
                desc=f"Client {self.idx} Epoch {self.current_epoch}",
                bar_format="\033[1m\033[94m{l_bar}{bar:50}\033[0m{r_bar}",
                unit="batches",
                unit_scale=True,
            )

            for batch in iterable:
                inputs, labels = batch
                self.state.inputs = inputs
                self.state.labels = labels

                # EVENT: on_optim_zero_grad_start
                self.optimizer.zero_grad()
                # EVENT: on_optim_zero_grad_end

                # Note: using ffcv dataloader, no need to explicitly move to device
                if self.cfg.datasets.format != "ffcv":
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.model.to(self.device)

                # Normal FL training scenario
                if self.amp:
                    with autocast('cuda'):
                        if hasattr(self.cfg.recipes, "ssl") and self.state.train_loop_mode == "federated_learning":
                            self.state.loss = self.model.ssl_encoder(inputs)
                        else:
                            # forward and loss_fn for most FL frameworks
                            self.state.outputs = self.model(inputs)
                            self.state.loss = self.loss_fn(self.state.outputs, labels)

                    # EVENT: on_backward_start
                    for algo in self.algorithms:
                        algo.on_backward_start(client=self, trainer=self)

                    self.scaler.scale(self.state.loss).backward()

                    # EVENT: on_backward_end
                    for algo in self.algorithms:
                        algo.on_backward_end(client=self, trainer=self)

                    if not self.skip_optimizer_step_flag:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()

                else:
                    self.state.outputs = self.model(inputs)
                    self.state.loss = self.loss_fn(self.state.outputs, labels)
                    # EVENT: on_backward_start
                    self.state.inputs = inputs
                    self.state.labels = labels
                    for algo in self.algorithms:
                        algo.on_backward_start(client=self, trainer=self)
                    self.state.loss.backward()
                    # EVENT: on_backward_end
                    for algo in self.algorithms:
                        algo.on_backward_end(client=self, trainer=self)

                    if not self.skip_optimizer_step_flag:
                        self.optimizer.step()

                # EVENT: on_optim_step_end
                self.state.labels = labels
                for algo in self.algorithms:
                    algo.on_optim_step_end(client=self, trainer=self, local_epoch=i)
                self.monitor.on_optim_step_end(client=self, trainer=self)

                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                # EVENT: on_train_batch_end
                self.current_step += 1

            # EVENT: on_train_epoch_end
            for algo in self.algorithms:
                algo.on_train_epoch_end(client=self, trainer=self)

            self.monitor.on_train_epoch_end(client=self, trainer=self)

            if (self.current_epoch + 1) % self.local_val_frequency == 0:
                # train_val
                self.val_loop()

                # EVENT: on_train_val_end
                self.monitor.on_train_val_end(client=self, trainer=self)

            if (
                self.state.train_loop_mode == "personalized_tuning"
                and (self.current_epoch + 1)
                % (self.local_val_frequency * self.local_epochs)
                == 0
            ):
                # train_test
                self.val_loop(mode='test')

                # EVENT: (new) on_train_test_end
                self.monitor.on_train_test_end(client=self, trainer=self)

            self.current_epoch += 1

        # EVENT: on_train_loop_end
        for algo in self.algorithms:
            algo.on_train_loop_end(client=self, trainer=self)
        
        self.model.to("cpu")


    @torch.no_grad()
    def val_loop(
        self,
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

        self.model = self.model.eval()
        self.model.to(self.device)

        if mode == "val":
            val_loader = self.val_loader
        elif mode == "test":
            val_loader = self.test_loader
        else:
            raise ValueError(
                "Wrong val_loop mode argument. It should be val (by default) or test."
            )

        if self.cfg.datasets.format == "beton":
            it = iter(val_loader)
            # it = FFCVClosingIterable(val_loader)
        else:
            it = val_loader

        iterable = tqdm(
            it,
            total=len(val_loader),
            desc=mode_str,
            bar_format="\033[1m\033[94m{l_bar}{bar:50}\033[0m{r_bar}",
            unit="batches",
            unit_scale=True,
        )

        for batch in iterable:
            inputs, labels = batch

            if self.cfg.datasets.format != "ffcv":
                inputs, labels = inputs.to(self.device), labels.to(self.device)

            # EVENT: on_forward_start
            if self.amp:
                with autocast('cuda'):
                    outputs = self.model(inputs)
            else:
                outputs = self.model(inputs)

            if labels.numel() == 1:
                labels = labels.unsqueeze(0)

            loss = self.loss_fn(outputs, labels)

            # EVENT: on_forward_end
            self.state.loss = loss.detach().cpu()
            self.state.outputs = outputs.detach().cpu()
            self.state.labels = labels.detach().cpu()
            self.monitor.on_forward_end(trainer=self)

        # EVENT: on_val_loop_end
        for algo in self.algorithms:
            algo.on_val_loop_end(trainer=self)
        val_acc, val_loss = self.monitor.on_val_loop_end(trainer=self)

        self.model.train()
        self.model.to("cpu")

        return val_acc, val_loss



class FlowerClient(fl.client.NumPyClient):
    def __init__(self, client: 'Client'):
        self.client = client

    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        """
        Returns the current model parameters as a list of NumPy arrays.
        The 'config' parameter is required by Flower but not used here.
        """
        return [param.detach().numpy() for param in self.client.model.parameters()]

    def set_parameters(self, parameters: List[np.ndarray]):
        """
        Sets the model parameters from a list of NumPy arrays.
        """
        for param, new_param in zip(self.client.model.parameters(), parameters):
            param.data = torch.tensor(new_param)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Trains the model on local data and returns updated parameters.
        """
        logger.info("Client: Starting training.")
        self.set_parameters(parameters)
        
        # Perform local training
        self.client.train_loop()
        
        # Retrieve updated parameters
        updated_parameters = [param.detach().numpy() for param in self.client.model.parameters()]
        
        # Number of training examples
        num_examples = len(self.client.train_loader)
        
        # Metrics can be extended as needed
        metrics = {}
        
        logger.info("Client: Training completed.")
        return updated_parameters, num_examples, metrics

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[float, int, Dict]:
        """
        Evaluates the model on local data and returns loss and accuracy.
        """
        logger.info("Client: Starting evaluation.")
        self.set_parameters(parameters)
        
        # Perform evaluation
        val_acc, val_loss = self.client.val_loop()
        
        # Number of evaluation examples
        num_examples = len(self.client.val_loader)
        
        # Metrics can be extended as needed
        metrics = {"accuracy": float(val_acc)}
        
        logger.info(f"Client: Evaluation completed with accuracy: {val_acc}, loss: {val_loss}.")
        return float(val_loss), num_examples, metrics
