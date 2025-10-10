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

import h5py

SEED = 43
random.seed(SEED)
np.random.seed(SEED)
num_clients = 2
num_classes = 2
# ROOT_DIR = "/home/ubuntu/tmp_tefl_v0/data/CIFAR10-C_ffcv/"
ROOT_DIR = "../../../../dataset/CelebA_ffcv/"
dir_path = ROOT_DIR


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
def generate_celeba(dir_path, num_clients, num_classes):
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

    h5_file = h5py.File(dir_path + "celeba.h5py", 'r')

    #### data loader list
    loader_list = []
    #### two sensitive attribute Male and Young
    sample_dict = {1:['001','101','011','111'],0:['001','011','101','111']}
    df_dict, df_dict_len = sample_fair_set(df,['Male','Young','Attractive'])

    pd_unbalance_y = sample_unfair(df_dict,0.1,'Young',['Male','Young','Attractive'],sample_dict)
    pd_unbalance_m = sample_unfair(df_dict,3,'Male',['Male','Young','Attractive'],sample_dict)
    df_dict = {'Young':pd_unbalance_y,'Male': pd_unbalance_m}
    sensi_name_list =  list(df_dict.keys())

    train_data = CelebaDatasetWithsensi(list(df_sample1[:int(len(df_sample1)*0.8)].index),
                                                image_feature, 
                                                df_sample1[:int(len(df_sample1)*0.8)],  # df_use
                                                target_index = int(att_list.index('Attractive')),  # target_index
                                                sensi_index_list = [int(att_list.index('Young')),
                                                                    int(att_list.index('Male'))],  # sensi_index_list
                                                transform = transform_train)

    # TODO
    trainset = None
    testset = None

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
    corruption_csv = os.path.join(
        file_dir, "utils/imagenet_c_bar/cifar10_new_corruptions.csv"
    )
    corruption_bar_dict = read_corruption_csv(corruption_csv)

    for node_id in range(num_clients):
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
    generate_celeba(dir_path, num_clients, num_classes)
