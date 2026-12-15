"""Compare pretrained COCO models on a fixed, public list of image IDs."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import ultralytics
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
VEHICLES = ("bicycle", "car", "motorcycle", "bus", "truck")
CONF = 0.35


def evaluate(coco, ids, categories, predictions):
    if not predictions:
        raise ValueError("No vehicle detections. Check the model and class names.")
    evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
    evaluator.params.imgIds = ids
    evaluator.params.catIds = sorted(categories.values())
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # Micro counts at IoU=0.50. Ignore crowd matches and duplicate area slices.
    tp = fp = fn = 0
    for row in evaluator.evalImgs:
        if row is None or row["aRng"] != evaluator.params.areaRng[0]:
            continue
        keep = (np.array(row["dtScores"]) >= CONF) & ~row["dtIgnore"][0]
        hits = int(np.count_nonzero(row["dtMatches"][0][keep]))
        tp += hits
        fp += int(keep.sum()) - hits
        fn += int(np.count_nonzero(row["gtIgnore"] == 0)) - hits
    return {
        "AP50": round(float(evaluator.stats[1]), 6),
        "AP50_95": round(float(evaluator.stats[0]), 6),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(tp / max(1, tp + fp), 6),
        "recall": round(tp / max(1, tp + fn), 6),
        "F1": round(2 * tp / max(1, 2 * tp + fp + fn), 6),
    }


def run(weights, coco, categories, images):
    model = YOLO(str(weights))
    classes = [k for k, v in model.names.items() if v in categories]
    if len(classes) != len(categories):
        raise ValueError("Expected all five COCO vehicle categories.")
    options = dict(device="cpu", imgsz=640, conf=0.001, iou=0.7,
                   classes=classes, max_det=300, verbose=False)
    for _ in range(5):
        model.predict(np.zeros((640, 640, 3), np.uint8), **options)
    times, predictions = [], []
    for num, (image_id, path) in enumerate(images.items(), start=1):
        frame = cv2.imread(str(path))
        meta = coco.imgs[image_id]
        if frame is None or frame.shape[:2] != (meta["height"], meta["width"]):
            raise ValueError(f"Invalid source image: {path.name}")
        start = perf_counter()
        result = model.predict(frame, **options)[0]
        times.append(perf_counter() - start)
        for x, y, right, bottom, score, label in result.boxes.data.tolist():
            predictions.append(dict(image_id=image_id,
                                    category_id=categories[result.names[int(label)]],
                                    bbox=[x, y, right - x, bottom - y], score=score))
        if num % 50 == 0:
            print(f"{weights.name} {num}/{len(images)}", flush=True)
    metrics = evaluate(coco, list(images), categories, predictions)
    return dict(weights=weights.name, sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                predict_fps=round(len(times) / sum(times), 2),
                median_ms=round(float(np.median(times)) * 1000, 2),
                p95_ms=round(float(np.percentile(times, 95)) * 1000, 2),
                **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, nargs="+")
    parser.add_argument("--models", type=Path, nargs="+", default=[Path("yolov8n.pt"), Path("yolov8s.pt")])
    parser.add_argument("--output", type=Path, default=Path("runs/coco400.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ids = list(map(int, (HERE / "coco400.txt").read_text().split()))
    if len(ids) != 400 or len(set(ids)) != 400:
        raise ValueError("Expected exactly 400 unique validation IDs.")
    coco = COCO(str(args.annotations))
    categories = {cat["name"]: k for k, cat in coco.cats.items() if cat["name"] in VEHICLES}
    if set(categories) != set(VEHICLES):
        raise ValueError("Wrong annotation file.")
    images = {}
    for i in ids:
        name = coco.imgs[i]["file_name"]
        path = next((p / name for p in args.images if (p / name).is_file()), None)
        if not path:
            raise FileNotFoundError(name)
        images[i] = path
    annotations = coco.loadAnns(coco.getAnnIds(imgIds=ids, catIds=list(categories.values()), iscrowd=False))
    report = dict(images=len(images), positive_images=len({a["image_id"] for a in annotations}),
                  boxes={k: sum(a["category_id"] == v for a in annotations) for k, v in categories.items()},
                  python=platform.python_version(), torch=torch.__version__, opencv=cv2.__version__,
                  ultralytics=ultralytics.__version__, threads=torch.get_num_threads(),
                  confidence=CONF, models=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for weights in args.models:
        metrics = run(weights, coco, categories, images)
        report["models"].append(metrics)
        print(metrics, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
