from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms


CLASSES = ("defect", "ok")
IMAGE_SIZE = (144, 96)
ARCHITECTURE = "mobilenet"
WEIGHTS = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1


def fit_image(image):
    height, width = IMAGE_SIZE
    return ImageOps.pad(image, (width, height), Image.Resampling.BILINEAR, color=(235, 235, 235))


def image_transform(training=False):
    steps = [transforms.Lambda(fit_image)]
    if training:
        steps.append(transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08))
    pretrained = WEIGHTS.transforms()
    steps.extend([transforms.ToTensor(), transforms.Normalize(pretrained.mean, pretrained.std)])
    return transforms.Compose(steps)


def new_model(pretrained=False):
    model = models.mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint does not contain MobileNetV3-Small weights")
    if tuple(checkpoint["classes"]) != CLASSES or tuple(checkpoint["image_size"]) != IMAGE_SIZE:
        raise ValueError("Checkpoint classes or image size do not match this model")
    model = new_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
