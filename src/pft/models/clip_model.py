import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from pft.models.utils import prompt_templates


class CLIP(nn.Module):
    def __init__(self, backbone="ViT-B/32", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.model, _ = clip.load(backbone, device="cpu")

    def forward(self, images, text_features):
        image_features = self.model.encode_image(images)

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        logits = 100.0 * image_features @ text_features.T

        return logits

    def encode_text(self, text):
        return self.model.encode_text(text.to(next(self.model.parameters()).device))

class CLIPClassifier(nn.Module):
    def __init__(self, clip_model, num_classes=10):
        super().__init__()
        self.clip_model = clip_model
        self.classifier = nn.Linear(512, num_classes)  # Adjust depending on the CLIP model version

    def forward(self, images):
        image_features = self.clip_model.encode_image(images)
        return self.classifier(image_features)
    
    
def init_text_tokens(class_names):
    template = random.choice(prompt_templates)

    texts = [template.format(class_name.strip()) for class_name in class_names]

    text_tokens = clip.tokenize(texts)

    return text_tokens

