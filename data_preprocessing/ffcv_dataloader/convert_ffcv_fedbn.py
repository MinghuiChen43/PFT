"""
federated learning with different aggregation strategy on benchmark exp.
"""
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
import argparse


from ffcv.writer import DatasetWriter
from ffcv.fields import RGBImageField, IntField
from torch.utils.data import random_split

class DigitsDataset(Dataset):
    def __init__(self, data_path, channels, percent=0.1, filename=None, train=True, transform=None):
        if filename is None:
            if train:
                if percent >= 0.1:
                    for part in range(int(percent*10)):
                        if part == 0:
                            self.images, self.labels = np.load(os.path.join(data_path, 'partitions/train_part{}.pkl'.format(part)), allow_pickle=True)
                        else:
                            images, labels = np.load(os.path.join(data_path, 'partitions/train_part{}.pkl'.format(part)), allow_pickle=True)
                            self.images = np.concatenate([self.images,images], axis=0)
                            self.labels = np.concatenate([self.labels,labels], axis=0)
                else:
                    self.images, self.labels = np.load(os.path.join(data_path, 'partitions/train_part0.pkl'), allow_pickle=True)
                    data_len = int(self.images.shape[0] * percent*10)
                    self.images = self.images[:data_len]
                    self.labels = self.labels[:data_len]
            else:
                self.images, self.labels = np.load(os.path.join(data_path, 'test.pkl'), allow_pickle=True)
        else:
            self.images, self.labels = np.load(os.path.join(data_path, filename), allow_pickle=True)

        self.transform = transform
        self.channels = channels
        self.labels = self.labels.astype(np.longlong).squeeze()

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        if self.channels == 1:
            image = Image.fromarray(image, mode='L')
        elif self.channels == 3:
            image = Image.fromarray(image, mode='RGB')
        else:
            raise ValueError("{} channel is not allowed.".format(self.channels))

        if self.transform is not None:
            image = self.transform(image)

        return image, label
    
def prepare_data(args):
    # Prepare data
    transform_mnist = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            # transforms.PILToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    transform_svhn = transforms.Compose([
            # transforms.Resize([28,28]),
            # transforms.PILToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    transform_usps = transforms.Compose([
            # transforms.Resize([28,28]),
            transforms.Grayscale(num_output_channels=3),
            # transforms.PILToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    transform_synth = transforms.Compose([
            # transforms.Resize([28,28]),
            # transforms.PILToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    transform_mnistm = transforms.Compose([
            # transforms.PILToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    # MNIST
    mnist_trainset     = DigitsDataset(data_path="../../data/digit_fedbn/data/MNIST", channels=1, percent=args.percent, train=True,  transform=transform_mnist)
    total_size = len(mnist_trainset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size
    mnist_trainset, mnist_val = random_split(mnist_trainset, [train_size, val_size])
    mnist_testset      = DigitsDataset(data_path="../../data/digit_fedbn/data/MNIST", channels=1, percent=args.percent, train=False, transform=transform_mnist)

    # SVHN
    svhn_trainset      = DigitsDataset(data_path='../../data/digit_fedbn/data/SVHN', channels=3, percent=args.percent,  train=True,  transform=transform_svhn)
    total_size = len(svhn_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    svhn_trainset, svhn_val = random_split(svhn_trainset, [train_size, test_size])
    svhn_testset       = DigitsDataset(data_path='../../data/digit_fedbn/data/SVHN', channels=3, percent=args.percent,  train=False, transform=transform_svhn)

    # USPS
    usps_trainset      = DigitsDataset(data_path='../../data/digit_fedbn/data/USPS', channels=1, percent=args.percent,  train=True,  transform=transform_usps)
    total_size = len(usps_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    usps_trainset, usps_val = random_split(usps_trainset, [train_size, test_size])
    usps_testset       = DigitsDataset(data_path='../../data/digit_fedbn/data/USPS', channels=1, percent=args.percent,  train=False, transform=transform_usps)

    # Synth Digits
    synth_trainset     = DigitsDataset(data_path='../../data/digit_fedbn/data/SynthDigits/', channels=3, percent=args.percent,  train=True,  transform=transform_synth)
    total_size = len(synth_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    synth_trainset, synth_val = random_split(synth_trainset, [train_size, test_size])
    synth_testset      = DigitsDataset(data_path='../../data/digit_fedbn/data/SynthDigits/', channels=3, percent=args.percent,  train=False, transform=transform_synth)

    # MNIST-M
    mnistm_trainset     = DigitsDataset(data_path='../../data/digit_fedbn/data/MNIST_M/', channels=3, percent=args.percent,  train=True,  transform=transform_mnistm)
    total_size = len(mnistm_trainset)
    train_size = int(0.9 * total_size)
    test_size = total_size - train_size
    mnistm_trainset, mnistm_val = random_split(mnistm_trainset, [train_size, test_size])
    mnistm_testset      = DigitsDataset(data_path='../../data/digit_fedbn/data/MNIST_M/', channels=3, percent=args.percent,  train=False, transform=transform_mnistm)

    # train_loaders = [mnist_train_loader, svhn_train_loader, usps_train_loader, synth_train_loader, mnistm_train_loader]
    # test_loaders  = [mnist_test_loader, svhn_test_loader, usps_test_loader, synth_test_loader, mnistm_test_loader]

    train_datasets = [mnist_trainset, svhn_trainset, usps_trainset, synth_trainset, mnistm_trainset] # 54000 65931 6561 9000 9297
    val_datasets = [mnist_val, svhn_val, usps_val, synth_val, mnist_val] # 6000 7326 730 1000 6000
    test_datasets = [mnist_testset, svhn_testset, usps_testset, synth_testset, mnistm_testset] # 10000 26032 2007 2000 209

    return train_datasets, val_datasets, test_datasets

def generate_Digit5(dir_path, args):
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
    train_datasets, val_datasets, test_datasets = prepare_data(args)

    # name of each client dataset
    domains = ['MNIST', 'SVHN', 'USPS', 'SynDigits', 'MNIST-M']
    for node_id, d in enumerate(domains):
        print("Domain: ", node_id)

        train_writer = DatasetWriter(
            train_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256
                ),
                "label": IntField(),
            },
        )
        
        train_writer.from_indexed_dataset(train_datasets[node_id])

        val_writer = DatasetWriter(
            val_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256
                ),
                "label": IntField(),
            },
        )
        val_writer.from_indexed_dataset(val_datasets[node_id])

        test_writer = DatasetWriter(
            test_path + str(node_id) + ".beton",
            {
                "image": RGBImageField(
                    max_resolution=256
                ),
                "label": IntField(),
            },
        )
        test_writer.from_indexed_dataset(test_datasets[node_id])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', action='store_true', help ='whether to make a log')
    parser.add_argument('--test', action='store_true', help ='test the pretrained model')
    parser.add_argument('--percent', type = float, default= 0.1, help ='percentage of dataset to train')
    parser.add_argument('--lr', type=float, default=1e-2, help='learning rate')
    parser.add_argument('--batch', type = int, default= 32, help ='batch size')
    parser.add_argument('--iters', type = int, default=100, help = 'iterations for communication')
    parser.add_argument('--wk_iters', type = int, default=1, help = 'optimization iters in local worker between communication')
    parser.add_argument('--mode', type = str, default='fedbn', help='fedavg | fedprox | fedbn')
    parser.add_argument('--mu', type=float, default=1e-2, help='The hyper parameter for fedprox')
    parser.add_argument('--save_path', type = str, default='../checkpoint/digits', help='path to save the checkpoint')
    parser.add_argument('--resume', action='store_true', help ='resume training from the save path checkpoint')
    args = parser.parse_args()
    random.seed(1)
    np.random.seed(1)
    SAVE_DIR = "./Digit5_ffcv/"
    dir_path = SAVE_DIR
    generate_Digit5(dir_path, args)