"""Convert BDD100K detection annotations into YOLO labels for the same split."""

import argparse
import json
import math
from pathlib import Path

import yaml
from PIL import Image

NAMES = ["bus", "car", "motorcycle", "truck"]
CATEGORY_MAP = {name: i for i, name in enumerate(NAMES)}


def convert_box(label, width, height):
    category = label.get("category")
    box = label.get("box2d")
    if category not in CATEGORY_MAP or not box:
        return None
    try:
        values = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in values):
        return None
    x1, y1, x2, y2 = values
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    coords = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
              (x2 - x1) / width, (y2 - y1) / height)
    return f"{CATEGORY_MAP[category]} " + " ".join(f"{v:.6f}" for v in coords)


def convert_split(annotation, images, output):
    items = json.loads(annotation.read_text(encoding="utf-8"))
    written = 0
    output.mkdir(exist_ok=True, parents=True)
    for entry in items:
        name = Path(entry["name"]).name
        path = images / name
        if not path.is_file():
            continue
        with Image.open(path) as image:
            lines = [line for label in entry.get("labels", [])
                     if (line := convert_box(label, *image.size)) is not None]
        (output / (path.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        written += 1
    print(f"{images.name}: {written} label files, {len(items) - written} missing images")
    if not written:
        raise ValueError(f"No matching images under {images}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Folder containing images/")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--size", choices=["100k", "10k"], default="100k")
    args = parser.parse_args()
    config = {"path": args.root.resolve().as_posix(), "names": NAMES}
    for split in ("train", "val"):
        annotation = args.annotations / f"bdd100k_labels_images_{split}.json"
        relative = Path("images") / args.size / split
        convert_split(annotation, args.root / relative, args.root / "labels" / args.size / split)
        config[split] = relative.as_posix()
    (args.root / "bdd100k_data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    main()
