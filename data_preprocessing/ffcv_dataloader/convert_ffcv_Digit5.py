import numpy as np
import os
import random
import torchvision.transforms as transforms
import torch.utils.data as data
from os import path
from scipy.io import loadmat
from PIL import Image
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms


from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch


MEANS = [
    [0.1307, 0.1307, 0.1307],
    [0.4379, 0.4440, 0.4731],
    [0.2473, 0.2473, 0.2473],
    [0.4828, 0.4603, 0.4320],
    [0.4595, 0.4629, 0.4097],
]
STDS = [
    [0.3015, 0.3015, 0.3015],
    [0.1161, 0.1192, 0.1017],
    [0.2665, 0.2665, 0.2665],
    [0.1960, 0.1938, 0.1977],
    [0.1727, 0.1603, 0.1785],
]

SUBSET = True
MINIMUM_TRAINSET = 7000
RAW_DIR = "/localscratch/chenmh.15899687.0/digit_data"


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


def prepare_data():
    # Prepare data
    im_size = 32
    transform_mnist = transforms.Compose(
        [
            transforms.Resize(im_size),
            transforms.Grayscale(num_output_channels=3),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[0], STDS[0]),
        ]
    )

    transform_svhn = transforms.Compose(
        [
            transforms.Resize(im_size),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[1], STDS[1]),
        ]
    )

    transform_usps = transforms.Compose(
        [
            transforms.Resize(im_size),
            transforms.Grayscale(num_output_channels=3),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[2], STDS[2]),
        ]
    )

    transform_synth = transforms.Compose(
        [
            transforms.Resize((im_size, im_size)),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[3], STDS[3]),
        ]
    )

    transform_mnistm = transforms.Compose(
        [
            transforms.Resize(im_size),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[4], STDS[4]),
        ]
    )

    # MNIST
    mnist_trainset = torchvision.datasets.MNIST(
        root=RAW_DIR, train=True, transform=transform_mnist, download=True
    )

    if SUBSET:
        subset_size = MINIMUM_TRAINSET
        remain_size = len(mnist_trainset) - subset_size
        mnist_trainset, _ = class_balanced_split(
            mnist_trainset, subset_size, remain_size
        )

    total_size = len(mnist_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    # class balanced split
    mnist_trainset, mnist_val = class_balanced_split(
        mnist_trainset, train_size, val_size
    )
    # mnist_trainset, mnist_val = random_split(mnist_trainset, [train_size, val_size])

    mnist_testset = torchvision.datasets.MNIST(
        root=RAW_DIR, train=False, transform=transform_mnist, download=True
    )
    # print(f'MNIST: {len(mnist_testset)}')

    # SVHN
    svhn_trainset = torchvision.datasets.SVHN(
        root=RAW_DIR, split="train", transform=transform_svhn, download=True
    )
    if SUBSET:
        subset_size = MINIMUM_TRAINSET
        remain_size = len(svhn_trainset) - subset_size
        svhn_trainset, _ = class_balanced_split(svhn_trainset, subset_size, remain_size)

    total_size = len(svhn_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    svhn_trainset, svhn_val = class_balanced_split(svhn_trainset, train_size, val_size)
    # svhn_trainset, svhn_val = random_split(svhn_trainset, [train_size, val_size])

    svhn_testset = torchvision.datasets.SVHN(
        root=RAW_DIR, split="test", transform=transform_svhn, download=True
    )
    # print(f'SVHN: {len(svhn_testset)}')

    # USPS
    usps_trainset = torchvision.datasets.USPS(
        root=RAW_DIR, train=True, transform=transform_usps, download=True
    )
    if SUBSET:
        subset_size = MINIMUM_TRAINSET
        remain_size = len(usps_trainset) - subset_size
        usps_trainset, _ = class_balanced_split(usps_trainset, subset_size, remain_size)

    total_size = len(usps_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size

    usps_trainset, usps_val = class_balanced_split(usps_trainset, train_size, val_size)
    # usps_trainset, usps_val = random_split(usps_trainset, [train_size, test_size])

    usps_testset = torchvision.datasets.USPS(
        root=RAW_DIR, train=False, transform=transform_usps, download=True
    )
    # print(f'USPS: {len(usps_testset)}')

    # Synth Digits
    synth_trainset = ImageFolder(
        RAW_DIR + "/synthetic_digits/imgs_train", transform=transform_synth
    )
    if SUBSET:
        subset_size = MINIMUM_TRAINSET
        remain_size = len(synth_trainset) - subset_size
        synth_trainset, _ = class_balanced_split(
            synth_trainset, subset_size, remain_size
        )
    total_size = len(synth_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    synth_trainset, synth_val = class_balanced_split(
        synth_trainset, train_size, val_size
    )
    # synth_trainset, synth_val = random_split(synth_trainset, [train_size, test_size])

    synth_testset = ImageFolder(
        RAW_DIR + "/synthetic_digits/imgs_valid", transform=transform_synth
    )
    # print(f'SYNTH: {len(synth_testset)}')

    # MNIST-M
    mnistm_trainset = ImageFolder(RAW_DIR + "/mnistm/train", transform=transform_mnistm)

    if SUBSET:
        subset_size = MINIMUM_TRAINSET
        remain_size = len(mnistm_trainset) - subset_size
        mnistm_trainset, _ = class_balanced_split(
            mnistm_trainset, subset_size, remain_size
        )
    total_size = len(mnistm_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    mnistm_trainset, mnist_val = class_balanced_split(
        mnistm_trainset, train_size, val_size
    )
    # mnistm_trainset, mnistm_val = random_split(mnistm_trainset, [train_size, val_size])

    mnistm_testset = ImageFolder(RAW_DIR + "/mnistm/test", transform=transform_mnistm)
    # print(f'MNISTM: {len(mnistm_testset)}')

    train_datasets = [
        mnist_trainset,
        svhn_trainset,
        usps_trainset,
        synth_trainset,
        mnistm_trainset,
    ]
    val_datasets = [mnist_val, svhn_val, usps_val, synth_val, mnist_val]
    test_datasets = [
        mnist_testset,
        svhn_testset,
        usps_testset,
        synth_testset,
        mnistm_testset,
    ]

    return train_datasets, val_datasets, test_datasets


if __name__ == "__main__":
    # ROOT_DIR = "./Digit5/"
    # data_path = ROOT_DIR
    # SAVE_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Digit5/"
    # SAVE_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Digit5_224/"
    # SAVE_DIR = "./Digit5_ffcv/"
    SAVE_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Digit5_ffcv/"
    dir_path = SAVE_DIR

    # if not os.path.exists(dir_path):
    #     os.makedirs(dir_path)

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

    # prepare the data
    train_datasets, val_datasets, test_datasets = prepare_data()

    # name of each client dataset
    domains = ["MNIST", "SVHN", "USPS", "SynDigits", "MNIST-M"]
    for node_id, d in enumerate(domains):
        print("Domain: ", node_id)

        train_writer = DatasetWriter(
            train_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(max_resolution=256),
                "label": IntField(),
            },
        )
        train_writer.from_indexed_dataset(train_datasets[node_id])

        val_writer = DatasetWriter(
            val_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(max_resolution=256),
                "label": IntField(),
            },
        )
        val_writer.from_indexed_dataset(val_datasets[node_id])

        test_writer = DatasetWriter(
            test_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(max_resolution=256),
                "label": IntField(),
            },
        )
        test_writer.from_indexed_dataset(test_datasets[node_id])
