from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms


CLASSES = ("defect", "ok")
IMAGE_SIZE = (144, 96)


def fit_image(image):
    height, width = IMAGE_SIZE
    return ImageOps.pad(image, (width, height), Image.Resampling.BILINEAR, color=(235, 235, 235))


def image_transform(training=False, architecture="simple"):
    steps = [transforms.Lambda(fit_image)]
    if training:
        steps.append(transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08))
    normalization = transforms.Normalize((0.5,) * 3, (0.5,) * 3)
    if architecture == "mobilenet":
        pretrained = models.MobileNet_V3_Small_Weights.DEFAULT.transforms()
        normalization = transforms.Normalize(pretrained.mean, pretrained.std)
    steps.extend([transforms.ToTensor(), normalization])
    return transforms.Compose(steps)


class ScreenshotCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((3, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 3 * 2, 48), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(48, len(CLASSES)),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def new_model(architecture, pretrained=False):
    if architecture == "simple":
        return ScreenshotCNN()
    if architecture == "mobilenet":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
        return model
    raise ValueError(f"Unknown architecture: {architecture}")


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES or tuple(checkpoint["image_size"]) != IMAGE_SIZE:
        raise ValueError("Checkpoint classes or image size do not match this model")
    model = new_model(checkpoint.get("architecture", "simple"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
