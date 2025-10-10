import torch
import numpy as np
from torch import channels_last
from torch import nn
from torch.nn import Module
import torch.nn.functional as F
from copy import deepcopy
from omegaconf import DictConfig
from typing import Tuple
from peft import LoftQConfig, LoraConfig, get_peft_model
import copy

# timm pre-trained model
from timm import list_models, create_model

# huggingface pre-trained transformer
from transformers import (
    ResNetModel,
    ViTModel,
    ViTForImageClassification,
)

# using composer blur pool for acceleration
from composer.functional import apply_blurpool, apply_gyro_dropout

from opacus.validators import ModuleValidator
from pft.models.prefix_tuning_model_wrapper import PrefixTuningModel
from pft.models.timm_lora import LoRA_ViT_timm
from pft.models.vit_adapter import ViT_Adapter
from pft.models.clip_model import CLIP
from pft.models.lstm import BiLSTM_TextClassification, LSTMNet

from loguru import logger

from calflops import calculate_flops

from utils.pyssl import builders



def get_model_arch(cfg: DictConfig) -> Module:
    model_name = cfg.models.name
    # loading model from timm
    if model_name in list_models():
        # evaluated vgg16, resnet18
        model_arch = create_model(
            model_name,
            pretrained=cfg.models.pretrained,
            num_classes=cfg.models.num_classes,
        )
    # loading pre-trained transformer from huggingface
    elif model_name == "vit-mae-base":  #! SSL-MAE VIT-B (n param: 86M)
        model_arch = ViTForImageClassification.from_pretrained("facebook/vit-mae-base")
    elif model_name == "vit-base":  #! SUP VIT-B
        model_arch = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
    elif model_name == "dino-resnet-50":  #! SSL-DINO RN50 (n param: 23M)
        model_arch = ResNetModel.from_pretrained("Ramos-Ramos/dino-resnet-50")
    elif model_name == "DigitModel":
        model_arch = DigitModel()
    elif model_name == "openAICLIP_vitb":
        import clip
        from pft.models.clip_model import CLIPClassifier
        clip_model, preprocess = clip.load("ViT-B/32")
        model_arch = CLIPClassifier(clip_model=clip_model, num_classes=cfg.models.num_classes)
        for param in model_arch.parameters():
            param.requires_grad = False
        for param in model_arch.classifier.parameters():
            param.requires_grad = True
    elif model_name == "lstm":
        model_arch = LSTMNet(hidden_dim=512, num_classes=cfg.models.num_classes)
    else:
        raise NotImplementedError("This model is not supported by our library")

    # if hasattr(cfg.models, "prefix_tuning"):
    #     model_arch = PrefixTuningModel(args=cfg)

    if hasattr(cfg.models, "blurpool"):
        apply_blurpool(model_arch)
    
    # Note: opacus package do not support BN layers with DP (replace it with other norm, like group norm)
    if cfg.recipes.dp.enabled:
        model_arch = ModuleValidator.fix(model_arch)

    if not hasattr(model_arch, "head"):
        if hasattr(model_arch, "classifier"):
            head = deepcopy(model_arch.classifier)
            model_arch.classifier = nn.Identity()
        elif hasattr(model_arch, "proj_3d"):
            head = deepcopy(model_arch.proj_3d)
            model_arch.proj_3d = nn.Identity()
        else:
            logger.info("Iterating named_parameters")
            last_name = ""
            for name, param in model_arch.named_parameters():
                last_name = name
                # logger.info(f"Name: {name}")
                # logger.info(f"Param: {type(param)}")
            if "fc" in last_name:
                head = deepcopy(model_arch.fc)
                model_arch.fc = nn.Identity()
            else:
                # TODO: to support loading feature extraction model
                raise ValueError(
                    "Not found head, classifier, or the final fully-connected layers."
                )

        model_arch = BaseHeadSplit(model_arch, head)
    else:
        head = deepcopy(model_arch.head)
        model_arch.head = nn.Identity()
        model_arch = BaseHeadSplit(model_arch, head)

    if hasattr(cfg.models, "peft"):
        if cfg.models.peft.name == "lora":
            lora_config = LoraConfig(target_modules=["qkv"])
            model_arch = copy.deepcopy(get_peft_model(model_arch, lora_config))
            for param in model_arch.parameters():
                param.requires_grad = False
            for name, param in model_arch.named_parameters():
                if "lora" in name:
                    param.requires_grad = True
        elif cfg.models.peft.name == "adapter":
            pass
            # TODO: current version only support some timm vit models
            # We shoule never load adaptor from here. Load it after the pretrained weights is loaded
            # model_arch = ViT_Adapter(model_arch)
    
    if hasattr(cfg.recipes, "ssl"):
        if cfg.recipes.ssl.enabled:
            if cfg.recipes.ssl.ssl_algo == "simclr":
                model_arch.ssl_encoder = builders.SimCLR(model_arch.base, model_arch.base.num_features, image_size=cfg.datasets.input_size[0])
            elif cfg.recipes.ssl.ssl_algo == "simclrv2":
                model_arch.ssl_encoder = builders.SimCLRv2(model_arch.base, model_arch.base.num_features, image_size=cfg.datasets.input_size[0])
            elif cfg.recipes.ssl.ssl_algo == "moco":
                model_arch.ssl_encoder = builders.MoCo(model_arch.base, model_arch.base.num_features, image_size=cfg.datasets.input_size[0])
            elif cfg.recipes.ssl.ssl_algo == "barlowtwins":
                model_arch.ssl_encoder = builders.BarlowTwins(model_arch.base, model_arch.base.num_features, image_size=cfg.datasets.input_size[0])
            else:
                raise ValueError("Not supported SSL algorithm.")
            
    return model_arch


def calculate_model_flops(model: Module, input_shape: Tuple[int, int, int, int]):
    # input_shape should be tuple: (batch_size, channel_num, input_height, input_width)
    # input_shape = (1, 3, 224, 224)
    flops, macs, params = calculate_flops(
        model=model, input_shape=input_shape, output_as_string=True, output_precision=4
    )
    logger.info(f"Model FLOPs: {flops};   MACs: {macs};   Params:{params}.\n")


class BaseHeadSplit(Module):
    def __init__(self, base, head):
        super(BaseHeadSplit, self).__init__()

        self.base = base
        self.head = head

    def forward(self, x):
        out = self.base(x)
        out = self.head(out)

        return out

    def freeze_base(self):
        for param in self.base.parameters():
            param.requires_grad = False

    def freeze_head(self):
        for param in self.head.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        for name, param in self.base.named_parameters():
            param.requires_grad = True

        for name, param in self.head.named_parameters():
            param.requires_grad = True


class DigitModel(Module):
    def __init__(self, num_classes=10, **kwargs):
        super(DigitModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 5, 1, 2)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 5, 1, 2)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 5, 1, 2)
        self.bn3 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(6272, 2048)
        self.bn4 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))

        x = x.contiguous().view(x.shape[0], -1)

        x = self.fc1(x)
        x = self.bn4(x)
        x = F.relu(x)

        x = self.fc2(x)
        x = self.bn5(x)
        x = F.relu(x)

        x = self.classifier(x)
        return x
