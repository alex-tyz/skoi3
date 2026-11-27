import argparse
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from model import CLASSES, image_transform, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Classify one UI screenshot")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "results/web/model.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        model, checkpoint = load_checkpoint(args.model)
        transform = image_transform(architecture=checkpoint.get("architecture", "simple"))
        with Image.open(args.image) as source:
            image = transform(ImageOps.exif_transpose(source).convert("RGB"))
    except (FileNotFoundError, UnidentifiedImageError, ValueError) as error:
        parser.error(str(error))
    with torch.inference_mode():
        scores = model(image.unsqueeze(0)).softmax(dim=1)[0]
    print(f"Class: {CLASSES[scores.argmax().item()]}")
    for name, score in zip(CLASSES, scores.tolist()):
        print(f"{name}: {score:.1%}")


if __name__ == "__main__":
    main()
