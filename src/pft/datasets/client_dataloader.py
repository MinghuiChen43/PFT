import torch
import os
import json
import numpy as np
from omegaconf import DictConfig
from typing import Union

from ffcv.loader import Loader, OrderOption
from ffcv.transforms import (
    ToTensor,
    ToDevice,
    ToTorchImage,
    Convert,
    RandomHorizontalFlip,
)
from torchvision import transforms
from ffcv.fields.decoders import (
    IntDecoder,
    RandomResizedCropRGBImageDecoder,
)
from ffcv.transforms.common import Squeeze

from torchvision.transforms import Normalize

from loguru import logger

from wilds import get_dataset
from wilds.common.data_loaders import get_train_loader

from torch.utils.data import DataLoader, Subset


DOMAINNET_DOMAIN = {
    0: "clipart",
    1: "infograph",
    2: "painting",
    3: "quickdraw",
    4: "real",
    5: "sketch",
}


# def calculate_stats(cfg, loader):
#     # Initialize variables to accumulate the channel-wise sums
#     total_mean = 0.0
#     total_var = 0.0

#     # Iterate through the dataset and calculate channel-wise sums
#     num_samples = 0


#     # Calculate the mean and std
#     mean = total_mean / num_samples
#     std = total_var / num_samples

#     logger.info(mean)
#     logger.info(std)
#     exit(1)

#     return mean, std


# ref: https://www.kaggle.com/code/kozodoi/computing-dataset-mean-and-std
# ref: https://kozodoi.me/blog/20210308/compute-image-stats
def calculate_stats(cfg, loader):
    num_channels = 3
    psum = torch.tensor([0.0] * num_channels)
    psum_sq = torch.tensor([0.0] * num_channels)

    image_w = 0
    image_h = 0

    for image, _ in loader:
        if image_w == 0 or image_h == 0:
            image_w = image.size(2)
            image_h = image.size(3)
        psum += image.float().sum(axis=[0, 2, 3])
        psum_sq += (torch.pow(image.float(), 2)).sum(axis=[0, 2, 3])

    # mean and std
    count = len(loader) * image_w * image_h
    total_mean = psum / count
    total_var = (psum_sq / count) - (total_mean**2)
    total_std = torch.sqrt(total_var)

    # output
    logger.info("Mean: " + str(total_mean))
    logger.info("Std:  " + str(total_std))

    return total_mean, total_std


def get_client_loader(
    cfg: DictConfig, client_idx: int, type: str
) -> Union[torch.utils.data.DataLoader, Loader]:
    if "train" in type:
        train = True
    else:
        train = False
    if cfg.datasets.format == "beton":
        # Random resized crop
        image_pipeline = [
            RandomResizedCropRGBImageDecoder(
                cfg.datasets.input_size, scale=(1.0, 1.0), ratio=(1.0, 1.0)
            )
        ]

        if train:
            image_pipeline.extend(
                [
                    RandomHorizontalFlip(),
                ]
            )

        if "train" in type:
            last_dir = "train/"
        elif type == "val":
            last_dir = "val/"
        elif type == "test":
            last_dir = "test/"
        else:
            raise ValueError("Data loader type should be train, val, or test.")
        data_dir = os.path.join(
            cfg.datasets.root, cfg.datasets.name + "_ffcv", last_dir
        )

        data_file = data_dir + str(client_idx) + ".beton"

        # Data decoding and augmentation
        if cfg.models.amp:
            convert_type = torch.float16
        else:
            convert_type = torch.float32

        # if not specify mean std, automatically calculate client-wise mean std
        if not cfg.datasets.specify_mean_std:
            dataset_path = "./dataset.json"
            if not os.path.exists(dataset_path):
                with open(dataset_path, "w") as fp:
                    json.dump({}, fp)

            with open(dataset_path, "r") as fp:
                data_dict = json.load(fp=fp)

            if cfg.datasets.name not in data_dict:
                data_dict[cfg.datasets.name] = {}

            if str(client_idx) in data_dict[cfg.datasets.name]:
                mean = data_dict[cfg.datasets.name][str(client_idx)]["mean"]
                std = data_dict[cfg.datasets.name][str(client_idx)]["std"]
            else:
                dryrun_image_pipeline = [
                    RandomResizedCropRGBImageDecoder(
                        cfg.datasets.input_size, scale=(1.0, 1.0), ratio=(1.0, 1.0)
                    ),
                    ToTensor(),
                    ToTorchImage(channels_last=True),
                    Convert(convert_type),
                ]

                label_pipeline = [
                    IntDecoder(),
                    ToTensor(),
                    ToDevice(torch.device(cfg.models.device), non_blocking=True),
                    Squeeze(),
                ]
                pipelines = {"image": dryrun_image_pipeline, "label": label_pipeline}
                dryrun_loader = Loader(
                    data_file,
                    batch_size=1,
                    pipelines=pipelines,
                    num_workers=cfg.datasets.num_workers,
                )
                mean, std = calculate_stats(cfg, dryrun_loader)

                if str(client_idx) not in data_dict[cfg.datasets.name]:
                    data_dict[cfg.datasets.name][str(client_idx)] = {}

                data_dict[cfg.datasets.name][str(client_idx)]["mean"] = mean.tolist()
                data_dict[cfg.datasets.name][str(client_idx)]["std"] = std.tolist()

                with open(dataset_path, "w") as fp:
                    json.dump(data_dict, fp)
        else:
            logger.info("Using the provided unified mean and std.")
            mean = torch.tensor(cfg.datasets.mean)
            std = torch.tensor(cfg.datasets.std)

        if "ssl" in type:
            image_pipeline.extend(
                [
                    ToTensor(),
                    # ToTorchImage(channels_last=True),
                    ToTorchImage(channels_last=False),
                    Convert(convert_type),
                    ToDevice(torch.device(cfg.models.device), non_blocking=True),
                ]
            )
        else:
            image_pipeline.extend(
                [
                    ToTensor(),
                    ToTorchImage(channels_last=True),
                    Convert(convert_type),
                    ToDevice(torch.device(cfg.models.device), non_blocking=True),
                    Normalize(mean, std),
                ]
            )
        label_pipeline = [
            IntDecoder(),
            ToTensor(),
            ToDevice(torch.device(cfg.models.device), non_blocking=True),
            Squeeze(),
        ]

        # Pipeline for each data field
        pipelines = {"image": image_pipeline, "label": label_pipeline}

        if train:
            # Note: quasi_random do not support ddp
            order = OrderOption.QUASI_RANDOM
            # order = OrderOption.RANDOM
            drop = True
        else:
            order = OrderOption.SEQUENTIAL
            drop = False

        loader = Loader(
            data_file,
            batch_size=cfg.datasets.batch_size,
            num_workers=cfg.datasets.num_workers,
            order=order,
            pipelines=pipelines,
            drop_last=drop,
        )

    # not support val split currently, only suitable for small datasets and not flexible for data augmentation
    elif cfg.datasets.format == "numpy":
        if "train" in type:
            last_dir = "train/"
        elif type == "val":
            last_dir = "val/"
        elif type == "test":
            last_dir = "test/"
        else:
            raise RuntimeError("Such data splitting does not exist")

        if train:
            drop = True
            shuffle = True
        else:
            drop = False
            shuffle = False
        
        train_data_dir = os.path.join(
            cfg.datasets.root, cfg.datasets.name + "_ffcv", last_dir
        )
        train_file = train_data_dir + str(client_idx) + ".npz"

        with open(train_file, "rb") as f:
            data = np.load(f, allow_pickle=True)["data"].tolist()

        if cfg.models.amp:
            convert_type = torch.float16
        else:
            convert_type = torch.float32

        if cfg.datasets.name == "Shakespeare":
            X = torch.Tensor(data["x"]).type(torch.int64)
            y = torch.Tensor(data["y"]).type(torch.int64)
        else:
            X = torch.Tensor(data["x"]).type(convert_type)
            y = torch.Tensor(data["y"]).type(torch.int64)
        data = [(x, y) for x, y in zip(X, y)]
        
        loader = torch.utils.data.DataLoader(
            data,
            cfg.datasets.batch_size,
            drop_last=drop,
            shuffle=shuffle,
            pin_memory=True,
            num_workers=cfg.datasets.num_workers,
        )

    elif cfg.datasets.format == "image":

        if "WILDS_" in cfg.datasets.name:
            dataset = get_dataset(dataset=cfg.datasets.name.replace("WILDS_", ""), root_dir=cfg.datasets.root, download=True)

            # Get the dataset subset
            data = dataset.get_subset(
                "test",
                transform=transforms.Compose(
                    [transforms.Resize(cfg.datasets.input_size), transforms.ToTensor()]
                ),
            )

            # Define the domain ID you want and filter indices
            domain_id = client_idx
            indices = [i for i, metadata in enumerate(data.metadata_array) if metadata[0] == domain_id]
            # Use Subset to create a filtered dataset
            filtered_data = Subset(data, indices)

            # Create a DataLoader for the filtered subset
            loader = DataLoader(filtered_data, batch_size=cfg.datasets.batch_size)
        else:
            raise ValueError("To be supported...")

    else:
        raise ValueError("Not supported dataset format.")

    return loader
