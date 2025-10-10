import numpy as np
import os
import random
import torchvision.transforms as transforms
import torch.utils.data as data
from os import path
from scipy.io import loadmat
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms


from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField


class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def balanced_class_sample(dataset, num_per_class):
    # Initialize dictionaries to collect data points for each class.
    collected_data = {}
    collected_labels = {}

    # Iterate through the dataset and collect data points for each class.
    for data, label in dataset:
        if label not in collected_data:
            collected_data[label] = []
            collected_labels[label] = []

        if len(collected_data[label]) < num_per_class:
            collected_data[label].append(data)
            collected_labels[label].append(label)

    # Combine the collected data points and labels to create the subset dataset.
    subset_data = []
    subset_labels = []

    for label in collected_data.keys():
        subset_data.extend(collected_data[label])
        subset_labels.extend(collected_labels[label])

    # Create a new CustomDataset instance for the subset.
    subset_dataset = CustomDataset(subset_data, subset_labels)

    return subset_dataset


def prepare_data():
    # Prepare data
    im_size = 28
    transform_mnist = transforms.Compose(
        [
            transforms.Resize(im_size),
            transforms.Grayscale(num_output_channels=3),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[0], STDS[0])
        ]
    )

    transform_svhn = transforms.Compose(
        [
            transforms.Resize(im_size),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[1], STDS[1])
        ]
    )

    transform_usps = transforms.Compose(
        [
            transforms.Resize(im_size),
            transforms.Grayscale(num_output_channels=3),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[2], STDS[2])
        ]
    )

    transform_synth = transforms.Compose(
        [
            transforms.Resize(im_size),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[3], STDS[3])
        ]
    )

    transform_mnistm = transforms.Compose(
        [
            transforms.Resize(im_size),
            # transforms.ToTensor(),
            # transforms.Normalize(MEANS[4], STDS[4])
        ]
    )

    # MNIST

    mnist_trainset = torchvision.datasets.MNIST(root="../../data/digit_fedbn", train=True, transform=transform_mnist, download=True)
    total_size = len(mnist_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    mnist_trainset, mnist_val = random_split(mnist_trainset, [train_size, val_size])
    mnist_testset = torchvision.datasets.MNIST(root="../../data/digit_fedbn", train=False, transform=transform_mnist, download=True)
    # print(f'MNIST: {len(mnist_testset)}')

    # SVHN
    svhn_trainset = torchvision.datasets.SVHN(root="../../data/digit_fedbn", split='train', transform=transform_svhn, download=True)
    total_size = len(svhn_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    svhn_trainset, svhn_val = random_split(svhn_trainset, [train_size, test_size])
    svhn_testset = torchvision.datasets.SVHN(root="../../data/digit_fedbn", split='test', transform=transform_svhn, download=True)
    # print(f'SVHN: {len(svhn_testset)}')

    # USPS
    usps_trainset = torchvision.datasets.USPS(root="../../data/digit_fedbn", train=True, transform=transform_usps, download=True)
    total_size = len(usps_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    usps_trainset, usps_val = random_split(usps_trainset, [train_size, test_size])
    usps_testset = torchvision.datasets.USPS(root="../../data/digit_fedbn", train=False, transform=transform_usps, download=True)
    # print(f'USPS: {len(usps_testset)}')

    # Synth Digits
    synth_trainset = ImageFolder(
        "./digit_data/synthetic_digits/imgs_train", transform=transform_synth
    )
    total_size = len(synth_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    synth_trainset, synth_val = random_split(synth_trainset, [train_size, test_size])
    synth_testset = ImageFolder(
        "./digit_data/synthetic_digits/imgs_valid", transform=transform_synth
    )
    # print(f'SYNTH: {len(synth_testset)}')

    # MNIST-M
    mnistm_trainset = ImageFolder(
        "./digit_data/mnistm/train", transform=transform_mnistm
    )
    total_size = len(mnistm_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    mnistm_trainset, mnistm_val = random_split(mnistm_trainset, [train_size, test_size])
    mnistm_testset = ImageFolder("./digit_data/mnistm/test", transform=transform_mnistm)
    # print(f'MNISTM: {len(mnistm_testset)}')

    train_datasets = [
        mnist_trainset,
        svhn_trainset,
        usps_trainset,
        synth_trainset,
        mnistm_trainset,
    ]  # 54000 65931 6561 9000 9297
    val_datasets = [
        mnist_val,
        svhn_val,
        usps_val,
        synth_val,
        mnist_val,
    ]  # 6000 7326 730 1000 6000
    test_datasets = [
        mnist_testset,
        svhn_testset,
        usps_testset,
        synth_testset,
        mnistm_testset,
    ]  # 10000 26032 2007 2000 209

    return train_datasets, val_datasets, test_datasets


def generate_Digit5(dir_path):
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

        train_writer.from_indexed_dataset(
            balanced_class_sample(train_datasets[node_id], 600)
        )

        val_writer = DatasetWriter(
            val_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(max_resolution=256),
                "label": IntField(),
            },
        )
        val_writer.from_indexed_dataset(
            balanced_class_sample(val_datasets[node_id], 70)
        )

        test_writer = DatasetWriter(
            test_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(max_resolution=256),
                "label": IntField(),
            },
        )
        test_writer.from_indexed_dataset(test_datasets[node_id])


if __name__ == "__main__":
    random.seed(1)
    np.random.seed(1)
    SAVE_DIR = "./Digit5_ffcv/"
    dir_path = SAVE_DIR
    generate_Digit5(dir_path)
