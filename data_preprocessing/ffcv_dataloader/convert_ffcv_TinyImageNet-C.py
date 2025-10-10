import numpy as np
import os
import sys
import random
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder, DatasetFolder

from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

from torch.utils.data import random_split
from torch.utils.data import Dataset
from PIL import Image
import albumentations as abm


SEED = 43
random.seed(SEED)
np.random.seed(SEED)
num_clients = 50
num_classes = 200
data_path = "/localscratch/chenmh.10616845.0/"
dir_path = (
    "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/TinyImageNet-C_ffcv/"
)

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


# http://cs231n.stanford.edu/tiny-imagenet-200.zip
# https://github.com/QinbinLi/MOON/blob/6c7a4ed1b1a8c0724fa2976292a667a828e3ff5d/datasets.py#L148
class ImageFolder_custom(DatasetFolder):
    def __init__(
        self, root, dataidxs=None, train=True, transform=None, target_transform=None
    ):
        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        imagefolder_obj = ImageFolder(self.root, self.transform, self.target_transform)
        self.loader = imagefolder_obj.loader
        if self.dataidxs is not None:
            self.samples = np.array(imagefolder_obj.samples)[self.dataidxs]
        else:
            self.samples = np.array(imagefolder_obj.samples)

    def __getitem__(self, index):
        path = self.samples[index][0]
        target = self.samples[index][1]
        target = int(target)
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target

    def __len__(self):
        if self.dataidxs is None:
            return len(self.samples)
        else:
            return len(self.dataidxs)


# Allocate data to users
def generate_dataset(dir_path, num_clients, num_classes):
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

    ori_trainset = ImageFolder_custom(
        root=data_path + "/tiny-imagenet-200/train/",
        transform=transforms.Resize(224),
    )
    testset = ImageFolder_custom(
        root=data_path + "/tiny-imagenet-200/val/",
        transform=transforms.Resize(224),
    )

    trainset, valset = random_split(ori_trainset, [0.9, 0.1])

    train_subset_list = random_split(
        trainset, [len(trainset) // num_clients] * num_clients
    )
    val_subset_list = random_split(valset, [len(valset) // num_clients] * num_clients)
    test_subset_list = random_split(
        testset, [len(testset) // num_clients] * num_clients
    )

    file_dir = os.path.dirname(os.path.realpath(__file__))
    corruption_csv = os.path.join(
        file_dir, "utils/imagenet_c_bar/imagenet_new_corruptions.csv"
    )
    corruption_bar_dict = read_corruption_csv(corruption_csv)

    for node_id in range(num_clients):
        print("Current node id: ", node_id)
        # Get Cifar10 data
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
                    build_transform(
                        name=name, severity=severity, dataset_type="imagenet"
                    ),
                    NumpyToPil(),
                ]
            )
        node_train_set = CorruptionDatasetSubset(
            subset=train_subset_list[node_id], transform=transform
        )
        node_val_set = CorruptionDatasetSubset(
            subset=val_subset_list[node_id], transform=transform
        )
        node_test_set = CorruptionDatasetSubset(
            subset=test_subset_list[node_id], transform=transform
        )

        train_writer = DatasetWriter(
            train_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        train_writer.from_indexed_dataset(node_val_set)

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
    generate_dataset(dir_path, num_clients, num_classes)
