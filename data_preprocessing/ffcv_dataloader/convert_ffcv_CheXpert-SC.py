import sys, os
from typing import Any

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_path)
import time
import numpy as np
import os
import random
import copy
import pandas as pd

import torch
from torchvision.transforms import v2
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


class CheXpertDatasetFCRO(Dataset):
    def __init__(
        self,
        csv_path,
        image_root_path,
        target_labels=None,
        sensitive_attribute="Race",
        shuffle=True,
        transform=None,
        mode="train",
        sheet=None,
        patch_indices=None,
        combination=None
    ):

        if target_labels is None:
            raise RuntimeError("Please pass in any target labels")
            target_labels = [
                "No Finding",
                "Pleural Effusion",
            ]

        self.image_root_path = image_root_path
        self.target_labels = target_labels if isinstance(target_labels, list) else [target_labels]
        self.sensitive_attributes = sensitive_attribute
        self.transform = transform
        self.mode = mode
        self.patch_indices=patch_indices

        if isinstance(self.sensitive_attributes, str):
            self.sensitive_attributes = [self.sensitive_attributes]

        self.df = pd.read_csv(csv_path)
        if "Pleural Effusion" in target_labels and len(target_labels) == 2:
            if combination == "male_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['No Finding'] == 1.0)]
            elif combination == "male_pleural":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['Pleural Effusion'] == 1.0)]
            elif combination == "female_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['No Finding'] == 1.0)]
            elif combination == "female_pleural":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['Pleural Effusion'] == 1.0)]
            elif combination is None:
                self.df = self.df
            else:
                raise NotImplementedError("There is no such combination of features")
        elif "Pneumonia" in target_labels and len(target_labels) == 2:
            if combination == "male_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['No Finding'] == 1.0)]
            elif combination == "male_pneumonia":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['Pneumonia'] == 1.0)]
            elif combination == "female_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['No Finding'] == 1.0)]
            elif combination == "female_pneumonia":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['Pneumonia'] == 1.0)]
            elif combination is None:
                self.df = self.df
            else:
                raise NotImplementedError("There is no such combination of features")
        elif "Lesion" in target_labels and len(target_labels) == 2:
            if combination == "male_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['No Finding'] == 1.0)]
            elif combination == "male_lesion":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['Lung Lesion'] == 1.0)]
            elif combination == "female_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['No Finding'] == 1.0)]
            elif combination == "female_lesion":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['Lung Lesion'] == 1.0)]
            elif combination is None:
                self.df = self.df
            else:
                raise NotImplementedError("There is no such combination of features")
        elif "Edema" in target_labels and len(target_labels) == 2:
            if combination == "male_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['No Finding'] == 1.0)]
            elif combination == "male_edema":
                self.df = self.df[(self.df['Sex'] == 'Male') & (self.df['Edema'] == 1.0)]
            elif combination == "female_nofinding":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['No Finding'] == 1.0)]
            elif combination == "female_edema":
                self.df = self.df[(self.df['Sex'] == 'Female') & (self.df['Edema'] == 1.0)]
            elif combination is None:
                self.df = self.df
            else:
                raise NotImplementedError("There is no such combination of features")
        else:
            raise NotImplementedError("There is no such diease.")

        for col in self.target_labels:
            if col in ["Edema", "Atelectasis"]:
                self.df[col].replace(-1, 1, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in ["Cardiomegaly", "Consolidation", "Pleural Effusion"]:
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in [
                "No Finding",
                "Enlarged Cardiomediastinum",
                "Lung Opacity",
                "Lung Lesion",
                "Pneumonia",
                "Pneumothorax",
                "Pleural Other",
                "Fracture",
                "Support Devices",
            ]:  # other labels
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            else:
                self.df[col].fillna(0, inplace=True)

        self.num_imgs = len(self.df)
        
        if self.sensitive_attributes is not None:
            for sa in self.sensitive_attributes:
                if sa == "Race":
                    self.df[sa] = self.df[sa].apply(lambda x: 1 if "White" in x else 0)
                elif sa == "Sex":
                    self.df[sa] = self.df[sa].apply(lambda x: 1 if x == "Male" else 0)
                elif sa == "Age":
                    self.df[sa] = self.df[sa].apply(lambda x: 1 if x > 60 else 0)

        # shuffle data
        if shuffle:
            data_index = list(range(self.num_imgs))
            np.random.shuffle(data_index)
            self.df = self.df.iloc[data_index]

        self.images_list = [
            os.path.join(self.image_root_path, path) for path in self.df["Path"].tolist()
        ]
        self.targets = self.df[self.target_labels].values.tolist()
        if self.sensitive_attributes is not None:
            self.a_dict = {}
            for attribute in self.sensitive_attributes:
                self.a_dict[attribute] = self.df[attribute].values.tolist()

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        image = Image.open(self.images_list[idx]).convert("RGB")


        if self.transform is not None:
            image = self.transform(image)

        target = torch.tensor(self.targets[idx]).view(-1)
        
        if self.sensitive_attributes == None:
            return image, target[-1]
        
        a = {}
        for k, v in self.a_dict.items():
            a[k] = torch.tensor(v[idx]).view(-1)

        return image, target[-1]

def get_chexpert_loader(
        csv_path,
        image_root_path,
        disease,
):
    if disease == "Pleural":
        target_labels = [
                "No Finding",
                "Pleural Effusion",
            ]
    elif disease == "Pneumonia":
        target_labels = [
                "No Finding",
                "Pneumonia",
            ]
    elif disease == "Lesion":
        target_labels = [
            "No Finding",
            "Lung Lesion",
            ]
    elif disease == "Edema":
        target_labels = [
            "No Finding",
            "Edema",
            ]
    else:
        raise NotImplementedError()
    
    transforms = v2.Compose([
        v2.Resize(size=(224, 224))
    ])

    train_val_dataset = CheXpertDatasetFCRO(
        csv_path=os.path.join(csv_path, "{}.csv".format("train")),
        image_root_path=image_root_path,
        target_labels=target_labels,
        sensitive_attribute="Sex",
        shuffle=True,
        transform=transforms,
        mode=None,
        sheet=None,
        patch_indices=None
    )

    proportions = [0.8, 0.2]
    lengths = [int(p * len(train_val_dataset)) for p in proportions]
    lengths[-1] = len(train_val_dataset) - sum(lengths[:-1])

    train_dataset, val_dataset = random_split(train_val_dataset, lengths)

    test_dataset = CheXpertDatasetFCRO(
        csv_path=os.path.join(csv_path, "{}.csv".format("valid")),
        image_root_path=image_root_path,
        target_labels=target_labels,
        sensitive_attribute="Sex",
        shuffle=True,
        transform=transforms,
        mode=None,
        sheet=None,
        patch_indices=None
    )

    return train_dataset, val_dataset, test_dataset



random.seed(1)
np.random.seed(1)

# ROOT_DIR = "../../data/DomainNet/"
# ROOT_DIR = "/localscratch/chenmh.15899687.0/"
SAVE_DIR = "../../data/ChexPertEdema_ffcv"
# data_path = ROOT_DIR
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



# Allocate data to users
def generate_ChextPert(dir_path, csv_path, image_root_path, disease):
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

    domains = ["female", "male"]
    

    for node_id in range(len(domains)):
        print("Node: ", node_id)
        node_train_set, node_val_set, node_test_set = get_chexpert_loader(csv_path, image_root_path, disease)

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
    generate_ChextPert(dir_path, "/fast/rjin02/Embed-Fair/sampled_data/edema", "/fast/rjin02/DataSets", "Edema")
