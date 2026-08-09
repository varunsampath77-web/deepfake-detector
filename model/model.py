import torch
import torch.nn as nn
from torchvision import models


def build_model():
    """
    Loads a pretrained EfficientNet-B0 and replaces the final layer
    so it outputs 2 classes instead of 1000 (ImageNet default).
    Class 0 = FAKE, Class 1 = REAL (depends on folder order — see train.py output)
    """
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model
