import os
import numpy as np
import torch
from torch.utils.data import Dataset

class NPZDataset(Dataset):
    def __init__(self, file_path):
        """
        Args:
            file_path (str): Path to the .npz file.
        """
        data = np.load(file_path, allow_pickle=True)['data'].item()
        self.x = data['x']
        self.y = data['y']

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        """
        Fetch a single sample by index.
        """
        return torch.tensor(self.x[idx], dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.long)
