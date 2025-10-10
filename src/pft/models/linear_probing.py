import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearProbingAdapter(nn.Module):
    def __init__(self, base_text_features, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.base_text_features = base_text_features

        self.prototypes = nn.Parameter(base_text_features.clone())

    def forward(self):
        return self.prototypes