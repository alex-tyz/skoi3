import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from model import ARCHITECTURE, CLASSES, IMAGE_SIZE, image_transform, new_model


ROOT = Path(__file__).resolve().parent
WEB_DATA = ROOT / "data/web"


def load_split(data, name, training=False):
    dataset = ImageFolder(data / name, transform=image_transform(training))
    if tuple(dataset.classes) != CLASSES:
        raise ValueError(f"Expected {CLASSES} in {data / name}, found {dataset.classes}")
    return dataset


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
    size = len(loader.dataset)
    return total_loss / size, correct / size


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV3-Small on web screenshots")
    parser.add_argument("--data", type=Path, default=WEB_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    train_data = load_split(args.data, "train", training=True)
    val_data = load_split(args.data, "val")
    train_batches = DataLoader(train_data, batch_size=32, shuffle=True)
    val_batches = DataLoader(val_data, batch_size=64)
    model = new_model(pretrained=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    with (args.output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        history = csv.writer(stream)
        history.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = run_epoch(model, train_batches, loss_fn, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_batches, loss_fn)
            history.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy])
            stream.flush()
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "architecture": ARCHITECTURE,
                            "image_size": IMAGE_SIZE, "epoch": epoch}, args.output / "model.pt")
            print(f"{epoch:02d} | train {train_loss:.4f}, {train_accuracy:.1%} | "
                  f"val {val_loss:.4f}, {val_accuracy:.1%}", flush=True)


if __name__ == "__main__":
    main()
