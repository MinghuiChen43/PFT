import numpy as np
import os
import random
import torchvision.transforms as transforms
import torch.utils.data as data
from os import path
from scipy.io import loadmat
from PIL import Image
from torch.utils.data import DataLoader

import torch
from torch.utils.data import Dataset
import pandas as pd
import glob
from PIL import Image
import os
import ujson

from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

from torch.utils.data import TensorDataset
from PIL import Image


random.seed(43)
np.random.seed(43)
# ROOT_DIR = "/localscratch/chenmh.61223108.0/tmp_dataset/"
ROOT_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/tiny_camelyon17/"
# SAVE_ROOT_DIR = (
#     "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/tiny_camelyon17/"
# )
SAVE_ROOT_DIR = (
    "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Camelyon17_ffcv/"
)
data_path = ROOT_DIR
dir_path = SAVE_ROOT_DIR
# dir_path = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/tiny_camelyon17_balanced_class/"
# dir_path = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/tiny_camelyon17_balanced_class_num/"
# dir_path = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/camelyon17_balanced_class/"
# dir_path = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/camelyon17_balanced_class_num/"

num_clients = 5

mean = 0.5
std = 0.5


def load_camelyon17(root, client_idx, train=True):
    if train:
        drop = True
        shuffle = True
        train_data_dir = os.path.join(root, "train/")
        train_file = train_data_dir + str(client_idx) + ".npz"
        with open(train_file, "rb") as f:
            data = np.load(f, allow_pickle=True)["data"].tolist()
    else:
        test_data_dir = os.path.join(root, "test/")
        test_file = test_data_dir + str(client_idx) + ".npz"
        with open(test_file, "rb") as f:
            data = np.load(f, allow_pickle=True)["data"].tolist()
        drop = False
        shuffle = False

    X = data["x"]
    y = data["y"]
    img_X = []
    for x_item in X:
        reverse_x = ((x_item * std) + mean) * 255
        reverse_x = reverse_x.transpose((1, 2, 0))
        image = Image.fromarray(np.uint8(reverse_x))
        img_X.append(image)

    data = [(x, y) for x, y in zip(img_X, y)]
    # dataset = TensorDataset(X, y)
    return data


def generate_camelyon17():
    # Setup directory for train/test data
    train_path = dir_path + "train/"
    test_path = dir_path + "test/"

    if not os.path.exists(train_path):
        os.makedirs(train_path)
    if not os.path.exists(test_path):
        os.makedirs(test_path)

    for idx in range(num_clients):
        node_train_dataset = load_camelyon17(data_path, client_idx=idx, train=True)
        node_test_dataset = load_camelyon17(data_path, client_idx=idx, train=False)

        train_writer = DatasetWriter(
            train_path + str(idx) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        train_writer.from_indexed_dataset(node_train_dataset)

        test_writer = DatasetWriter(
            test_path + str(idx) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        test_writer.from_indexed_dataset(node_test_dataset)


# based on numpy camelyon17
if __name__ == "__main__":
    generate_camelyon17()
