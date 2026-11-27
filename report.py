import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader

from model import CLASSES, load_checkpoint
from train import ROOT, load_split, run_epoch


NAMES = {"defect": "Дефект", "ok": "Норма"}


def predict_split(model, dataset, data_root):
    rows = []
    matrix = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    loss_sum = 0.0
    sample_paths = iter(dataset.samples)
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=64):
            logits = model(images)
            loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            scores, predictions = logits.softmax(dim=1).max(dim=1)
            for label, prediction, score in zip(labels.tolist(), predictions.tolist(), scores.tolist()):
                path, _ = next(sample_paths)
                matrix[label, prediction] += 1
                rows.append({"path": Path(path).relative_to(data_root).as_posix(),
                             "label": CLASSES[label], "prediction": CLASSES[prediction], "score": score})
    correct = matrix.diag().sum().item()
    return rows, {"images": len(rows), "correct": correct, "accuracy": correct / len(rows),
                  "loss": loss_sum / len(rows), "confusion": matrix.tolist()}


def plot_history(history, epoch, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [int(row["epoch"]) for row in history]
    for axis, metric, title in zip(axes, ("loss", "accuracy"), ("Ошибка", "Доля верных ответов")):
        for split, name in (("train", "Обучение"), ("val", "Валидация")):
            axis.plot(epochs, [float(row[f"{split}_{metric}"]) for row in history], label=name)
        axis.axvline(epoch, linestyle="--", color="0.55", label="Выбранная эпоха")
        axis.set(title=title, xlabel="Эпоха")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "training.png", dpi=130)
    plt.close(fig)


def plot_confusion(results, output, validation_title):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    labels = [NAMES[name] for name in CLASSES]
    for axis, split, title in zip(axes, ("val", "test"), (validation_title, "Тест на веб-формах")):
        values = results[split]["confusion"]
        max_count = max(map(max, values))
        axis.imshow(values, cmap="Blues", vmin=0, vmax=max_count)
        axis.set(title=title, xlabel="Предсказанный класс", ylabel="Фактический класс")
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(labels)), labels)
        for y, row in enumerate(values):
            for x, count in enumerate(row):
                axis.text(x, y, count, ha="center", va="center", color="white" if count > max_count / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / "confusion.png", dpi=130)
    plt.close(fig)


def plot_examples(records, data, output):
    examples = []
    for label in CLASSES:
        for is_correct in (True, False):
            record = next((row for row in records if row["label"] == label
                           and (row["prediction"] == label) == is_correct), None)
            if record is not None:
                examples.append(record)
    fig, axes = plt.subplots(1, len(examples), squeeze=False, figsize=(3 * len(examples), 4.8))
    for axis, row in zip(axes[0], examples):
        with Image.open(data / row["path"]) as source:
            axis.imshow(ImageOps.exif_transpose(source).convert("RGB"))
        axis.set_title(f'{NAMES[row["label"]]} → {NAMES[row["prediction"]]}\n{row["score"]:.1%}', fontsize=10)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output / "examples.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved weights and create report artifacts")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--test-root", type=Path, help="Data root containing the independent test folder")
    parser.add_argument("--validation-title", default="Валидация OwlEye")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    data = args.data.resolve()
    test_root = (args.test_root or data).resolve()
    output = args.output.resolve()
    torch.set_num_threads(3)
    model, checkpoint = load_checkpoint(output / "model.pt")
    with (output / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))

    architecture = checkpoint.get("architecture", "simple")
    train = load_split(data, "train", architecture=architecture)
    loss, accuracy = run_epoch(model, DataLoader(train, batch_size=64), nn.CrossEntropyLoss())
    results = {"train": {"images": len(train), "correct": round(len(train) * accuracy),
                         "accuracy": accuracy, "loss": loss}}
    validation = load_split(data, "val", architecture=architecture)
    _, results["val"] = predict_split(model, validation, data)
    test = load_split(test_root, "test", architecture=architecture)
    records, results["test"] = predict_split(model, test, test_root)
    if len(records) < 50:
        parser.error("The test set must contain at least 50 labeled screenshots")

    with (output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (test_root / "test/labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = {f'test/{row["path"]}': row for row in csv.DictReader(stream)}
    if len(labels) != len(records) or any(labels.get(row["path"], {}).get("class") != row["label"] for row in records):
        parser.error("The test manifest does not match the images and class folders")
    by_defect = {}
    for row in records:
        kind = labels[row["path"]]["defect_type"]
        summary = by_defect.setdefault(kind, {"images": 0, "correct": 0})
        summary["images"] += 1
        summary["correct"] += int(row["label"] == row["prediction"])

    epoch = checkpoint["epoch"]
    metrics = {"classes": CLASSES, "architecture": architecture, "epochs": len(history), "best_epoch": epoch,
               "parameters": sum(p.numel() for p in model.parameters()),
               "splits": results, "test_by_defect": by_defect}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    plot_history(history, epoch, output)
    plot_confusion(results, output, args.validation_title)
    plot_examples(records, test_root, output)
    for split, stats in results.items():
        print(f'{split}: {stats["correct"]}/{stats["images"]} ({stats["accuracy"]:.2%})')


if __name__ == "__main__":
    main()
