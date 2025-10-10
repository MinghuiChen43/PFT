import sys, os
from typing import Any

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_path)
import time
import numpy as np
import os
import random
import torchvision.transforms as transforms
from utils.dataset_utils import split_data, save_file
from os import path
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from collections import Counter

import ujson
from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

from sklearn.model_selection import train_test_split


# https://github.com/FengHZ/KD3A/blob/master/datasets/DomainNet.py
def read_domainnet_data(dataset_path, domain_name, split="train"):
    data_paths = []
    data_labels = []
    split_file = path.join(
        dataset_path, "splits", "{}_{}.txt".format(domain_name, split)
    )
    with open(split_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            data_path, label = line.split(" ")
            data_path = path.join(dataset_path, data_path)
            label = int(label)
            data_paths.append(data_path)
            data_labels.append(label)
    return data_paths, data_labels


class OldTop10DomainNetDataset(Dataset):
    def __init__(self, stratified_dataset, base_path=None) -> None:
        super().__init__()
        self.paths, self.text_labels = stratified_dataset
        label_dict = {
            "bird": 0,
            "feather": 1,
            "headphones": 2,
            "ice_cream": 3,
            "teapot": 4,
            "tiger": 5,
            "whale": 6,
            "windmill": 7,
            "wine_glass": 8,
            "zebra": 9,
        }
        self.labels = [label_dict[text] for text in self.text_labels]
        self.base_path = base_path if base_path is not None else "../data"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx) -> Any:
        img_path = self.paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path)

        if len(image.split()) != 3:
            image = transforms.Grayscale(num_output_channels=3)(image)

        return image, label


class DomainNet(Dataset):
    def __init__(self, data_paths, data_labels, domain_name):
        super(DomainNet, self).__init__()
        self.data_paths = data_paths
        self.data_labels = data_labels
        self.domain_name = domain_name

    def __getitem__(self, index):
        img = Image.open(self.data_paths[index])
        if not img.mode == "RGB":
            img = img.convert("RGB")
        label = self.data_labels[index]

        return img, label

    def __len__(self):
        return len(self.data_paths)


def get_domainnet_dloader(
    dataset_path,
    domain_name,
    train_path,
    test_path,
    sample_ratio=0.1,
    save_format="beton",
):
    train_data_paths, train_data_labels = read_domainnet_data(
        dataset_path, domain_name, split="train"
    )
    test_data_paths, test_data_labels = read_domainnet_data(
        dataset_path, domain_name, split="test"
    )

    train_dataset_full = DomainNet(train_data_paths, train_data_labels, domain_name)
    train_val_dataset = Subset(
        train_dataset_full,
        np.random.choice(
            len(train_dataset_full),
            14000,
            replace=False,
        ),
    )

    proportions = [0.8, 0.2]
    lengths = [int(p * len(train_val_dataset)) for p in proportions]
    lengths[-1] = len(train_val_dataset) - sum(lengths[:-1])

    train_dataset, val_dataset = random_split(train_val_dataset, lengths)

    test_dataset_full = DomainNet(test_data_paths, test_data_labels, domain_name)

    test_dataset = Subset(
        test_dataset_full,
        np.random.choice(
            len(test_dataset_full),
            6000,
            replace=False,
        ),
    )

    return train_dataset, val_dataset, test_dataset


random.seed(1)
np.random.seed(1)

# ROOT_DIR = "../../data/DomainNet/"
ROOT_DIR = "/localscratch/chenmh.15899687.0/"
SAVE_DIR = "../../../../dataset/DomainNet_ffcv"
data_path = ROOT_DIR
dir_path = SAVE_DIR


def stratified_split(X, y):
    sss = StratifiedShuffleSplit(n_splits=2, test_size=0.2, random_state=0)

    for train_index, test_index in sss.split(X, y):
        print("TRAIN:", train_index, "TEST:", test_index)
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        print(Counter(y_train))
        print(Counter(y_test))

    print(X_train.shape)
    print(y_train.shape)

    print(X_test.shape)
    print(y_test.shape)

    return (X_train, y_train), (X_test, y_test)


# final results: train, val, test is 1419, 157, 394
# top ten class {tiger, whale, feather, windmill, zebra, teapot, bird, circle, strawberry, bread}


# Generate the top ten classes of DomainNet
def generate_DomainNet_top10(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # Setup directory for train/test data
    train_path = os.path.join(dir_path, "train/")
    val_path = os.path.join(dir_path, "val/")
    test_path = os.path.join(dir_path, "test/")

    if not os.path.exists(train_path):
        os.makedirs(train_path)
    if not os.path.exists(val_path):
        os.makedirs(val_path)
    if not os.path.exists(test_path):
        os.makedirs(test_path)

    root = data_path + "rawdata"

    domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

    # classes = [
    #     "windmill",
    #     "whale",
    #     "zebra",
    #     "teapot",
    #     "feather",
    #     "tiger",
    #     "bird",
    #     "wine_glass",
    #     "ice_cream",
    #     "headphones",
    # ]

    # domains = ["clipart", "infograph", "painting", "real", "sketch"]
    urls = [
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/infograph.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip",
    ]
    http_head = "http://csr.bu.edu/ftp/visda/2019/multi-source/"
    # Get DomainNet data
    if not os.path.exists(root):
        os.makedirs(root)
        for d, u in zip(domains, urls):
            os.system(f"wget {u} -P {root}")
            os.system(f"unzip {root}/{d}.zip -d {root}")
            os.system(f"wget {http_head}domainnet/txt/{d}_train.txt -P {root}/splits")
            os.system(f"wget {http_head}domainnet/txt/{d}_test.txt -P {root}/splits")
            os.system(f"rm -f {root}/{d}.zip")

    print("Finished dataset download!")

    # select top 10 classes and calculate class minimum
    class_minimum = {}
    for node_id, site in enumerate(domains):
        site_paths = []
        site_labels = []
        site_name = os.path.join(root, site)

        subdirectories = [
            d
            for d in os.listdir(site_name)
            if os.path.isdir(os.path.join(site_name, d))
        ]

        # calculate minimum class num
        for each_class in subdirectories:
            paths = os.listdir(os.path.join(site_name, each_class))
            if node_id == 0:
                class_minimum[each_class] = len(paths)
            else:
                if len(paths) < class_minimum[each_class]:
                    class_minimum[each_class] = len(paths)

    print("All class minimum: ", class_minimum)
    # Sort the dictionary items by values in descending order
    sorted_items = sorted(class_minimum.items(), key=lambda x: x[1], reverse=True)
    # Take the top 10 items
    top_10_class_minimum = sorted_items[:10]

    # Convert the top 10 items back to a dictionary if needed
    top_10_class_minimum = dict(top_10_class_minimum)
    print("Top 10 class minimum: ", top_10_class_minimum)

    classes = list(top_10_class_minimum.keys())
    class_minimum_value = min(list(top_10_class_minimum.values()))

    for node_id, site in enumerate(domains):
        print("Node: ", node_id)
        site_paths = []
        site_labels = []
        site_name = os.path.join(root, site)

        for new_label, each_class in enumerate(classes):
            paths = os.listdir(os.path.join(site_name, each_class))
            count = 0
            for path in paths:
                path = os.path.join("{}/{}".format(site_name, each_class), path)
                # print(path)
                if count < class_minimum_value:
                    site_paths.append(path)
                    site_labels.append(new_label)
                    count += 1
                else:
                    break

        test_size = int(0.2 * len(site_paths))
        train_val_size = len(site_paths) - test_size

        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            site_paths,
            site_labels,
            test_size=test_size,
            train_size=train_val_size,
            stratify=np.array(site_labels),
        )

        val_size = int(0.1 * len(train_val_paths))
        train_size = len(train_val_paths) - val_size
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths,
            train_val_labels,
            test_size=val_size,
            train_size=train_size,
            stratify=train_val_labels,
        )
        domain_name = domains[node_id]
        node_train_dataset, node_val_dataset, node_test_set = (
            DomainNet(train_paths, train_labels, domain_name),
            DomainNet(val_paths, val_labels, domain_name),
            DomainNet(test_paths, test_labels, domain_name),
        )

        # train_stratified, test_stratified = stratified_split(
        #     np.asarray(site_paths), np.asarray(site_labels)
        # )
        # train_val_dataset, node_test_set = DomainNetDataset(
        #     train_stratified
        # ), DomainNetDataset(test_stratified)
        # proportions = [0.9, 0.1]
        # lengths = [int(p * len(train_val_dataset)) for p in proportions]
        # lengths[-1] = len(train_val_dataset) - sum(lengths[:-1])
        # node_train_dataset, node_val_dataset = random_split(train_val_dataset, lengths)

        train_writer = DatasetWriter(
            train_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )

        train_writer.from_indexed_dataset(node_train_dataset)

        val_writer = DatasetWriter(
            val_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256, compress_probability=1.0, jpeg_quality=50
                ),
                "label": IntField(),
            },
        )
        val_writer.from_indexed_dataset(node_val_dataset)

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


# Allocate data to users
def generate_DomainNet_whole(dir_path, sample_ratio=0.5, save_format="beton"):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # Setup directory for train/test data
    train_path = os.path.join(dir_path, "train/")
    val_path = os.path.join(dir_path, "val/")
    test_path = os.path.join(dir_path, "test/")

    if not os.path.exists(train_path):
        os.makedirs(train_path)
    if not os.path.exists(val_path):
        os.makedirs(val_path)
    if not os.path.exists(test_path):
        os.makedirs(test_path)

    root = data_path + "rawdata"

    domains = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
    # domains = ["clipart", "infograph", "painting", "real", "sketch"]
    urls = [
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/infograph.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip",
    ]
    http_head = "http://csr.bu.edu/ftp/visda/2019/multi-source/"
    # Get DomainNet data
    if not os.path.exists(root):
        os.makedirs(root)
        for d, u in zip(domains, urls):
            os.system(f"wget {u} -P {root}")
            os.system(f"unzip {root}/{d}.zip -d {root}")
            os.system(f"wget {http_head}domainnet/txt/{d}_train.txt -P {root}/splits")
            os.system(f"wget {http_head}domainnet/txt/{d}_test.txt -P {root}/splits")
            os.system(f"rm -f {root}/{d}.zip")

    print("Finished dataset download!")
    # rewrite save data seperately

    for node_id in range(len(domains)):
        print("Node: ", node_id)
        node_train_set, node_val_set, node_test_set = get_domainnet_dloader(
            root, domains[node_id], train_path, test_path, sample_ratio, save_format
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
    # generate_DomainNet_whole(dir_path, sample_ratio=0.5, save_format="beton")
    generate_DomainNet_top10(dir_path)
