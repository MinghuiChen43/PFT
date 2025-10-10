import numpy as np
import os
import sys
import random
import ujson
import torch
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as data
from torch.utils.data import random_split
from PIL import Image
from utils.dataset_utils import check, separate_data, split_data, save_file

from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField

SEED = 43
random.seed(SEED)
np.random.seed(SEED)
# num_clients = 50
num_clients = 100  # default
# num_clients = 5
num_classes = 10  # default
alpha = 0.1  # default
# ROOT_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Cifar10/"
# ROOT_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Cifar10-50clients/"
# ROOT_DIR = "/home/chenmh/projects/rrg-timsbc/chenmh/cmh_proj/dataset/Cifar10-dir1em1/"
# ROOT_DIR = "../../data/CIFAR10/"
ROOT_DIR = "../../../dataset/CIFAR10-100clients/"
dir_path = ROOT_DIR
batch_size = 10


class Cifar10Dataset(data.Dataset):
    def __init__(self, data, labels, transform=None, target_transform=None, channel=3):
        super(Cifar10Dataset, self).__init__()
        self.data = data
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform
        self.channel = channel

    def __getitem__(self, index):
        img, label = self.data[index], self.labels[index]
        if img.shape[2] != self.channel:
            # transpose to Image type,so that the transform function can be used
            img = Image.fromarray(np.uint8(np.asarray(img.transpose((1, 2, 0)))))

        elif img.shape[0] == 1:
            im = np.uint8(np.asarray(img))
            # turn the raw image into 3 channels
            im = np.vstack([im, im, im]).transpose((1, 2, 0))
            img = Image.fromarray(im)

        # do transform with PIL
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return img, label

    def __len__(self):
        return self.data.shape[0]


# Allocate data to users
def generate_cifar10(
    dir_path, num_clients, num_classes, niid, balance, partition, save_format
):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # Setup directory for train/test data
    config_path = dir_path + "config.json"
    train_path = dir_path + "train/"
    val_path = dir_path + "val/"
    test_path = dir_path + "test/"

    # if check(
    #     config_path,
    #     train_path,
    #     val_path,
    #     test_path,
    #     num_clients,
    #     num_classes,
    #     niid,
    #     balance,
    #     partition,
    # ):
    #     return

    # Get Cifar10 data
    transform = transforms.Compose(
        [
            transforms.Resize(32),
            transforms.PILToTensor(),
            # transforms.ToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root=dir_path + "rawdata", train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR10(
        root=dir_path + "rawdata", train=False, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=len(trainset.data), shuffle=False
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=len(testset.data), shuffle=False
    )

    for _, train_data in enumerate(trainloader, 0):
        trainset.data, trainset.targets = train_data
    for _, test_data in enumerate(testloader, 0):
        testset.data, testset.targets = test_data

    dataset_image = []
    dataset_label = []

    dataset_image.extend(trainset.data.cpu().detach().numpy())
    dataset_image.extend(testset.data.cpu().detach().numpy())
    dataset_label.extend(trainset.targets.cpu().detach().numpy())
    dataset_label.extend(testset.targets.cpu().detach().numpy())
    dataset_image = np.array(dataset_image)
    dataset_label = np.array(dataset_label)

    X, y, statistic = separate_data(
        (dataset_image, dataset_label),
        num_clients,
        num_classes,
        alpha,
        niid,
        balance,
        partition,
    )
    train_data, test_data = split_data(X, y)

    if save_format == "numpy":
        save_file(
            config_path,
            train_path,
            test_path,
            train_data,
            test_data,
            num_clients,
            num_classes,
            statistic,
            niid,
            balance,
            partition,
        )

    ##################### Save the file to Beton #####################
    else:
        config = {
            "num_clients": num_clients,
            "num_classes": num_classes,
            "non_iid": niid,
            "balance": balance,
            "partition": partition,
            "Size of samples for labels in clients": statistic,
            "alpha": alpha,
            "batch_size": batch_size,
        }

        with open(config_path, "w") as f:
            ujson.dump(config, f)

        domains = range(num_clients)

        for node_id, d in enumerate(domains):
            print("Domain: ", d)
            node_train_dataset, node_test_dataset = Cifar10Dataset(
                train_data[node_id]["x"], train_data[node_id]["y"]
            ), Cifar10Dataset(test_data[node_id]["x"], test_data[node_id]["y"])

            total_size = len(node_train_dataset)
            train_size = int(0.9 * total_size)
            val_size = total_size - train_size
            node_train_dataset, node_val_dataset = random_split(
                node_train_dataset, [train_size, val_size]
            )

            train_writer = DatasetWriter(
                train_path + str(node_id) + ".beton",
                {
                    "image": RGBImageField(max_resolution=256),
                    "label": IntField(),
                },
            )
            train_writer.from_indexed_dataset(node_train_dataset)

            val_writer = DatasetWriter(
                val_path + str(node_id) + ".beton",
                {
                    "image": RGBImageField(max_resolution=256),
                    "label": IntField(),
                },
            )
            val_writer.from_indexed_dataset(node_val_dataset)

            test_writer = DatasetWriter(
                test_path + str(node_id) + ".beton",
                {
                    "image": RGBImageField(max_resolution=256),
                    "label": IntField(),
                },
            )
            test_writer.from_indexed_dataset(node_test_dataset)


if __name__ == "__main__":
    # noniid - dir
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None

    generate_cifar10(
        dir_path,
        num_clients,
        num_classes,
        niid,
        balance,
        partition,
        save_format="beton",
    )
