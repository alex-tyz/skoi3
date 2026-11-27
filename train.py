import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from model import CLASSES, IMAGE_SIZE, image_transform, load_checkpoint, new_model


ROOT = Path(__file__).resolve().parent


def load_split(data, name, training=False, architecture="simple"):
    dataset = ImageFolder(data / name, transform=image_transform(training, architecture))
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
    parser = argparse.ArgumentParser(description="Train a screenshot classifier on CPU")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--architecture", choices=("simple", "mobilenet"), default="simple")
    parser.add_argument("--initialize", type=Path, help="Start from weights from an earlier experiment")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    train_data = load_split(args.data, "train", training=True, architecture=args.architecture)
    val_data = load_split(args.data, "val", architecture=args.architecture)
    train_batches = DataLoader(train_data, batch_size=32, shuffle=True)
    val_batches = DataLoader(val_data, batch_size=64)
    if args.initialize is None:
        model = new_model(args.architecture, pretrained=True)
    else:
        model, initial = load_checkpoint(args.initialize)
        if initial.get("architecture", "simple") != args.architecture:
            parser.error("--architecture must match the initial checkpoint")
    loss_fn = nn.CrossEntropyLoss()
    learning_rate = 0.0003 if args.architecture == "mobilenet" else 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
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
                torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "architecture": args.architecture,
                            "image_size": IMAGE_SIZE, "epoch": epoch}, args.output / "model.pt")
            print(f"{epoch:02d} | train {train_loss:.4f}, {train_accuracy:.1%} | "
                  f"val {val_loss:.4f}, {val_accuracy:.1%}", flush=True)


if __name__ == "__main__":
    main()
