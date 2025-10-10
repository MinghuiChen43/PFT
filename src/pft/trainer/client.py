import torch
import re

from copy import deepcopy
from omegaconf import DictConfig
from torch.optim.lr_scheduler import OneCycleLR
from torch.nn import Module, CrossEntropyLoss
from torch.optim import SGD, AdamW
# from torch.amp import GradScaler
from torch.cuda.amp import GradScaler, autocast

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

from utils.similarity_metric_utils import compute_kl_divergence, compute_euclidean_distance, compute_cosine_similarity, compute_cka


class Client(object):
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
        self.last_global_test_acc = 0.0

        self.best_global_test_acc_std = 0.0
        self.best_worst_client_test_acc = 0.0
        self.last_global_test_acc_std = 0.0
        self.last_worst_client_test_acc = 0.0
        self.last_avg_test_metric = 0.0
        self.best_avg_test_metric = 0.0

        # used for fedsoup series
        self.best_global_model_local_val_acc = 0.0

        # used for storing feature difference
        self.feat_diff_list = []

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
            self.scaler = GradScaler("cuda")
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

    # only support SNIP currently
    def gen_mask(self, algo="SNIP", sparsity_ratio=0.9, layerwise=False):
        self.mask_state_dict = deepcopy(self.model.state_dict())

        # calculate score
        self.scores = {}
        mask_model = self.model

        # Note: currently only tested timm vit, resnet
        for name, param in mask_model.named_parameters():
            if "weight" in name or "bias" in name:
                self.scores[name] = 0.0

        self.model.to(self.device)

        if algo == "grad" or algo == "SNIP" or algo == "rSNIP":
            # compute gradient
            self.model.train()
            mask_model.train()

        if self.cfg.datasets.format == "beton":
            it = iter(self.train_loader)
            # it = FFCVClosingIterable(self.train_loader)
        else:
            it = iter(self.train_loader)

        step = 0

        while step < self.masking_used_step:
            x, y = next(it)
            self.optimizer.zero_grad()

            if self.cfg.datasets.format != "ffcv":
                x, y = x.to(self.device), y.to(self.device)

            if self.cfg.models.amp:
                with autocast():
                    outputs = self.model(x)
                    loss = self.loss_fn(outputs, y)
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(x)
                loss = self.loss_fn(outputs, y)
                loss.backward()

            for name, param in mask_model.named_parameters():
                # TODO: currently only support conv-net, and need tuning for support different param naming type
                if "weight" in name or "bias" in name:
                    if algo == "grad":
                        if param.grad is not None:
                            self.scores[name] += (
                                torch.clone(param.grad.data).detach().abs_()
                            )
                    elif algo == "mag":
                        self.scores[name] += torch.clone(param.data).detach().abs_().cpu()
                    elif algo == "rand":
                        self.scores[name] += (
                            torch.randn_like(param.data).detach().abs_().cpu()
                        )
                    elif algo == "SNIP" or algo == "GraSP" or algo == "rSNIP":
                        if param.grad is not None:
                            self.scores[name] += (
                                torch.clone(param.grad.data * param.data)
                                .detach()
                                .abs_().cpu()
                            )
                            # prevent threshold value too small and cannot identify criticality difference
                            if step == 0:
                                self.scores[name] += (
                                    torch.clone(param.data * param.data).detach().abs_().cpu()
                                )
                    else:
                        raise ValueError("Not implemented.")

            step += 1

        # normalize score
        all_scores = torch.cat([torch.flatten(v) for v in self.scores.values()])
        norm = torch.sum(all_scores)
        for name in self.scores.keys():
            self.scores[name].div_(norm)

        if layerwise:
            for name in self.scores.keys():
                score = self.scores[name].to(self.device)

                if algo == "rSNIP":
                    k = int((1 - sparsity_ratio) * score.numel())
                else:
                    k = int(sparsity_ratio * score.numel())

                if not k < 1:
                    threshold, _ = torch.kthvalue(torch.flatten(score), k)
                    zero = torch.tensor([0.0]).to(self.device)
                    one = torch.tensor([1.0]).to(self.device)
                    if algo == "rSNIP":
                        self.mask_state_dict[name].copy_(
                            torch.where(score >= threshold, zero, one)
                        )
                    else:
                        self.mask_state_dict[name].copy_(
                            torch.where(score <= threshold, zero, one)
                        )
        else:
            global_scores = torch.cat([torch.flatten(v.cpu()) for v in self.scores.values()])

            if algo == "rSNIP":
                k = int((1 - sparsity_ratio) * global_scores.numel())
            else:
                k = int(sparsity_ratio * global_scores.numel())

            if not k < 1:
                threshold, _ = torch.kthvalue(global_scores, k)
                # logger.info(f"Sparsity threshold: {threshold}")
                for name in self.scores.keys():
                    score = self.scores[name].to(self.device)
                    zero = torch.tensor([0.0]).to(self.device)
                    one = torch.tensor([1.0]).to(self.device)

                    if algo == "rSNIP":
                        self.mask_state_dict[name].copy_(
                            torch.where(score >= threshold, zero, one)
                        )
                    else:
                        self.mask_state_dict[name].copy_(
                            torch.where(score <= threshold, zero, one)
                        )
        
        self.model.to("cpu")


    def apply_mask(self, masking_grad=True, reverse=False):
        # note: only apply mask in conv and linear
        # TODO: to support vit layers

        mask_model = self.model
        mask_model.to(self.device)

        for name, param in mask_model.named_parameters():
            if "weight" in name or "bias" in name:
                if param.grad is not None:

                    mask_name = name

                    if not reverse:
                        if masking_grad:
                            param.grad.data = param.grad.data.clone().mul_(
                                self.mask_state_dict[mask_name].to(self.device)
                            )
                        else:
                            param.data = param.data.clone().mul_(
                                self.mask_state_dict[mask_name].to(self.device)
                            )
                    else:
                        zero = torch.tensor([0.0]).to(self.device)
                        one = torch.tensor([1.0]).to(self.device)
                        reverse_mask = torch.where(
                            self.mask_state_dict[mask_name] == 1, zero, one
                        ).to(self.device)
                        if masking_grad:
                            param.grad.data = param.grad.data.clone().mul_(reverse_mask)
                        else:
                            param.data = param.data.clone().mul_(reverse_mask)
        

    def cal_feat_diff(self, ref_model=None, data_source="global", sim_metric="cosine"):
        # data source could be global, local and custom (TBD)
        # sim_metric could be cosine, euclidean, kl_divergence, or cka (Note: for cosine and cka, large value means large similarity, but for euclidean and kl_divergence is the opposite).
        # TODO: fixing the issue of computing CKA is not memory-efficient
        if ref_model is None:
            raise ValueError("Please provide reference model for feature difference calculation")

        data_loader_list = []
        if data_source == "local":
            data_loader_list.append(self.val_loader)
        elif data_source == "global":
            for client_idx in range(self.cfg.fed.num_clients):
                if client_idx != self.idx:
                    data_loader_list.append(get_client_loader(self.cfg, client_idx, type="val"))
        else:
            raise ValueError("To be supported for this data source")
        
        feat_diff = 0.0
        ref_model.to(self.device)
        self.model.to(self.device)
        for data_loader in data_loader_list:
            if self.cfg.datasets.format == "beton":
                it = iter(data_loader)
                # it = FFCVClosingIterable(data_loader)
            else:
                it = iter(data_loader)

            for batch in it:
                inputs, labels = batch

                if self.cfg.models.amp:
                    with autocast():
                        feat = self.model.base(inputs)
                        ref_feat = ref_model.base(inputs)
                        ref_outputs = ref_model(inputs)
                else:
                    feat = self.model.base(inputs)
                    ref_feat = ref_model.base(inputs)
                    ref_outputs = ref_model(inputs)
                
                sample_wise_loss = torch.nn.CrossEntropyLoss(reduction='none')
                weightings = sample_wise_loss(ref_outputs, labels)

                weightings.to("cpu")
                feat.to("cpu")
                ref_feat.to("cpu")
                if sim_metric == "cosine":
                    feat_diff += compute_cosine_similarity(feat, ref_feat, weights=weightings)
                elif sim_metric == "euclidean":
                    feat_diff += compute_euclidean_distance(feat, ref_feat, weights=weightings)
                elif sim_metric == "kl_divergence":
                    feat_diff += compute_kl_divergence(feat, ref_feat, weights=weightings)
                elif sim_metric == "cka":
                    feat_diff += compute_cka(feat, ref_feat, weights=weightings)
                else:
                    raise ValueError("Not supported feature similarity metric.")

        logger.info(f"Feature Difference: {feat_diff}")

        self.feat_diff_list.append(feat_diff)

        ref_model.to("cpu")
        self.model.to("cpu")

        return
