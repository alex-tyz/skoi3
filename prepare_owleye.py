import argparse
import csv
import hashlib
import random
from pathlib import Path

from PIL import Image, ImageOps


SOURCES = {"ok": "normal-aug", "defect": "bug-aug"}
TRAIN_PER_CLASS = 400
VAL_PER_CLASS = 100


def fingerprint(image):
    """Compare horizontal and vertical brightness gradients at low resolution."""
    gray = image.convert("L")
    horizontal = gray.resize((9, 8), Image.Resampling.LANCZOS)
    vertical = gray.resize((8, 9), Image.Resampling.LANCZOS)
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (horizontal.getpixel((x, y)) > horizontal.getpixel((x + 1, y)))
            value = (value << 1) | (vertical.getpixel((x, y)) > vertical.getpixel((x, y + 1)))
    return value


def main():
    parser = argparse.ArgumentParser(description="Prepare the small OwlEye train/val subset")
    parser.add_argument("source", type=Path, help="Folder containing extracted normal-aug and bug-aug")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    if any((args.output / part).exists() for part in ("train", "val")):
        parser.error("train or val already exists; choose a fresh output folder")

    rng = random.Random(42)
    pools = {}
    for label, folder in SOURCES.items():
        paths = sorted((args.source / folder).glob("*.jpg"))
        if len(paths) < TRAIN_PER_CLASS + VAL_PER_CLASS:
            parser.error(f"Too few JPG files in {folder}")
        rng.shuffle(paths)
        pools[label] = iter(paths)

    seen = set()
    train_hashes = []
    rows = []
    for split, count in (("train", TRAIN_PER_CLASS), ("val", VAL_PER_CLASS)):
        for label, pool in pools.items():
            target = args.output / split / label
            target.mkdir(parents=True)
            saved = 0
            for source in pool:
                blob_sha = hashlib.sha256(source.read_bytes()).hexdigest()
                if blob_sha in seen:
                    continue
                with Image.open(source) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
                mark = fingerprint(image)
                if split == "val" and any((mark ^ old).bit_count() <= 8 for old in train_hashes):
                    continue
                image.thumbnail((480, 480), Image.Resampling.LANCZOS)
                output = target / source.name
                image.save(output, quality=90, optimize=True)
                seen.add(blob_sha)
                if split == "train":
                    train_hashes.append(mark)
                rows.append([output.relative_to(args.output).as_posix(), split, label,
                             f"{SOURCES[label]}.rar", source.name, blob_sha])
                saved += 1
                if saved == count:
                    break
            if saved != count:
                raise RuntimeError(f"Only {saved} of {count} images could be selected for {split}/{label}")
            print(f"{split}/{label}: {saved}")

    with (args.output / "owleye_labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split", "class", "archive", "source_filename", "source_sha256"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
