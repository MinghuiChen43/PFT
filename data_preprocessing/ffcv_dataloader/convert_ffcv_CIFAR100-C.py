import numpy as np
import os
import sys
import random
import torch
import torchvision
import torchvision.transforms as transforms
from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

from torch.utils.data import random_split
from torch.utils.data import Dataset
from PIL import Image
import albumentations as abm

from copy import deepcopy
from sklearn.model_selection import train_test_split


SEED = 43
random.seed(SEED)
np.random.seed(SEED)
num_clients = 50
num_classes = 10
# ROOT_DIR = "/home/ubuntu/tmp_tefl_v0/data/CIFAR100-C_ffcv/"
ROOT_DIR = "../../../../dataset/CIFAR100-C_ffcv/"
dir_path = ROOT_DIR

from utils.corruptions import (
    gaussian_noise,
    shot_noise,
    impulse_noise,
    defocus_blur,
    glass_blur,
    motion_blur,
    zoom_blur,
    snow,
    frost,
    fog,
    brightness,
    contrast,
    elastic_transform,
    pixelate,
    jpeg_compression,
    speckle_noise,
    gaussian_blur,
    spatter,
    saturate,
)

from utils.imagenet_c_bar.utils.converters import PilToNumpy, NumpyToPil
from utils.imagenet_c_bar.transform_finder import build_transform


def rain(image, severity=1):
    if severity == 1:
        type = "drizzle"
    elif severity == 2 or severity == 3:
        type = "heavy"
    elif severity == 4 or severity == 5:
        type = "torrential"
    blur_value = 2 + severity
    bright_value = -(0.05 + 0.05 * severity)
    rain = abm.Compose(
        [
            abm.augmentations.transforms.RandomRain(
                rain_type=type,
                blur_value=blur_value,
                brightness_coefficient=1,
                always_apply=True,
            ),
            abm.augmentations.transforms.RandomBrightnessContrast(
                brightness_limit=[bright_value, bright_value], always_apply=True
            ),
        ]
    )
    width, height = image.size
    if height <= 60:
        scale_factor = 65.0 / height
        new_size = (int(width * scale_factor), 65)
        image = image.resize(new_size)
    return rain(image=np.array(image))["image"]


corruption_function = [
    gaussian_noise,
    shot_noise,
    impulse_noise,
    defocus_blur,
    glass_blur,
    motion_blur,
    zoom_blur,
    snow,
    frost,
    fog,
    brightness,
    contrast,
    elastic_transform,
    pixelate,
    jpeg_compression,
    speckle_noise,
    gaussian_blur,
    spatter,
    saturate,
    rain,
]


class corruption_transform(object):
    def __init__(self, idx, level=3):
        self.idx = idx
        self.level = level

    def __call__(self, img):
        corrupt_func = corruption_function[self.idx]
        c_img = corrupt_func(img.copy(), severity=self.level)
        img = Image.fromarray(np.uint8(c_img))
        return img


class CorruptionDatasetSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def read_corruption_csv(filename):
    with open(filename) as f:
        lines = [l.rstrip() for l in f.readlines()]
    corruptions = {}
    for line in lines:
        vals = line.split(",")
        if not vals:
            continue
        corruptions[vals[0]] = [float(v) for v in vals[1:]]
    return corruptions


class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def torch_dataset_to_list(dataset):
    # Initialize empty lists to store X and y
    X_list = []
    y_list = []

    # Iterate through the DataLoader to convert the data to NumPy
    for X, y in dataset:
        X_list.append(X)  # Convert the PyTorch tensor to a NumPy array
        y_list.append(y)  # Convert the PyTorch tensor to a NumPy array

    # Stack the lists of NumPy arrays to get the final X and y arrays
    # X = np.vstack(X_list)
    # y = np.concatenate(y_list)

    return X_list, y_list


def class_balanced_split(dataset, train_size, val_size):
    X, y = torch_dataset_to_list(dataset)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, train_size=train_size, stratify=y
    )
    train_set = CustomDataset(X_train, y_train)
    val_set = CustomDataset(X_val, y_val)
    return train_set, val_set


# Allocate data to users
def generate_CIFAR100(dir_path, num_clients, num_classes):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # Setup directory for train/test data
    train_path = dir_path + "train/"
    val_path = dir_path + "val/"
    test_path = dir_path + "test/"

    if not os.path.exists(train_path):
        os.makedirs(train_path)
    if not os.path.exists(val_path):
        os.makedirs(val_path)
    if not os.path.exists(test_path):
        os.makedirs(test_path)

    trainset = torchvision.datasets.CIFAR100(
        root=dir_path + "rawdata", train=True, download=True, transform=None
    )
    testset = torchvision.datasets.CIFAR100(
        root=dir_path + "rawdata", train=False, download=True, transform=None
    )

    train_subset_list = []
    test_subset_list = []

    total_train_size = len(trainset)
    total_test_size = len(testset)

    for idx in range(num_clients - 1):
        train_subset_size = total_train_size // num_clients
        train_remain_size = len(trainset) - train_subset_size
        train_subset, train_remain = class_balanced_split(
            trainset, train_subset_size, train_remain_size
        )
        trainset = deepcopy(train_remain)

        test_subset_size = total_test_size // num_clients
        test_remain_size = len(testset) - test_subset_size
        test_subset, test_remain = class_balanced_split(
            testset, test_subset_size, test_remain_size
        )
        testset = deepcopy(test_remain)
        train_subset_list.append(deepcopy(train_subset))
        test_subset_list.append(deepcopy(test_subset))
        if idx == num_clients - 2:
            train_subset_list.append(deepcopy(train_remain))
            test_subset_list.append(deepcopy(test_remain))

    # old version
    # train_subset_list = random_split(
    #     trainset, [len(trainset) // num_clients] * num_clients
    # )
    # test_subset_list = random_split(
    #     testset, [len(testset) // num_clients] * num_clients
    # )

    file_dir = os.path.dirname(os.path.realpath(__file__))

    # share the same corruption type with CIFAR10
    corruption_csv = os.path.join(
        file_dir, "utils/imagenet_c_bar/cifar10_new_corruptions.csv"
    )
    corruption_bar_dict = read_corruption_csv(corruption_csv)

    for node_id in range(num_clients):
        # Get CIFAR100 data
        if node_id < len(corruption_function):
            transform = corruption_transform(idx=node_id)
        else:
            c_bar_idx = node_id - 20
            names = corruption_bar_dict.keys()
            name = list(names)[c_bar_idx]
            severities = corruption_bar_dict[name]
            severity = severities[len(severities) // 2]
            transform = transforms.Compose(
                [
                    PilToNumpy(),
                    build_transform(name=name, severity=severity, dataset_type="cifar"),
                    NumpyToPil(),
                ]
            )
        node_train_set = CorruptionDatasetSubset(
            subset=train_subset_list[node_id], transform=transform
        )
        node_test_set = CorruptionDatasetSubset(
            subset=test_subset_list[node_id], transform=transform
        )

        total_size = len(node_train_set)
        train_size = int(0.9 * total_size)
        val_size = total_size - train_size

        node_train_set, node_val_set = class_balanced_split(
            node_train_set, train_size, val_size
        )
        # old version
        # node_train_set, node_val_set = random_split(
        #     node_train_set, [train_size, val_size]
        # )

        train_writer = DatasetWriter(
            train_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        train_writer.from_indexed_dataset(node_train_set)

        val_writer = DatasetWriter(
            val_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        val_writer.from_indexed_dataset(node_val_set)

        test_writer = DatasetWriter(
            test_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        test_writer.from_indexed_dataset(node_test_set)


if __name__ == "__main__":
    generate_CIFAR100(dir_path, num_clients, num_classes)
