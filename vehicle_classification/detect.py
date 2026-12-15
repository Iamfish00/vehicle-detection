"""Run vehicle detection on a file, a folder, a webcam or an RTSP stream."""

import argparse
import csv
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, time_ns

import cv2

ROOT = Path(__file__).resolve().parents[1]
ROAD = ("bicycle", "car", "motorcycle", "bus", "truck")
TRANSPORT = ROAD + ("train", "boat", "airplane")
IMAGES = {".jpg", ".jpeg", ".bmp", ".png", ".webp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".webm"}


def density(count):
    """Three display bands for objects visible in a single frame."""
    if count > 10:
        return "high"
    return "moderate" if count > 5 else "low"


def overlay(frame, counts, fps):
    """Blend only the top strip. The frame is updated in place."""
    rows = [f"{name}: {count}" for name, count in counts.most_common()]
    total = sum(counts.values())
    level = density(total)
    accent = {"low": (145, 220, 75), "moderate": (60, 184, 255), "high": (87, 85, 255)}[level]
    roi = frame[:40 + 26 * len(rows)]
    panel = roi.copy()
    panel[:] = (34, 23, 15)
    cv2.addWeighted(panel, 0.68, roi, 0.32, 0, roi)
    heading = f"{total} vehicles | {level} | {fps:.1f} FPS"
    for i, line in enumerate([heading] + rows):
        cv2.putText(roi, line, (10, 24 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, accent if i == 0 else (245, 245, 245), 1, cv2.LINE_AA)
    return frame


def select_classes(names, scope):
    if scope == "all":
        return dict(names)
    wanted = ROAD if scope == "road" else TRANSPORT
    selected = {k: v for k, v in names.items() if v.lower() in wanted}
    if not selected:
        raise ValueError("Unknown class names. Use --scope all for a custom detector.")
    return selected


def detect(model, frame, classes, args):
    started = perf_counter()
    result = model.predict(frame, classes=list(classes), conf=args.conf, iou=0.7,
                           imgsz=args.imgsz, device=args.device, verbose=False)[0]
    counts = Counter(classes[i] for i in result.boxes.cls.int().tolist())
    annotated = result.plot(line_width=2)
    fps = 1 / max(perf_counter() - started, 1e-9)
    return overlay(annotated, counts, fps), counts


def get_sources(source):
    if source.isdecimal():
        return [int(source)]
    if source.startswith(("rtsp://", "http://", "https://")):
        return [source]
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEOS)
        if not files:
            raise ValueError(f"Thư mục không có video: {path}")
        return files
    if not path.is_file() or path.suffix.lower() not in IMAGES | VIDEOS:
        raise ValueError(f"Không tìm thấy ảnh hoặc video hợp lệ: {path}")
    return [path]


def save_image(path, frame):
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Không ghi được ảnh: {path}")


def run_source(model, source, classes, args):
    live = not isinstance(source, Path)
    image = not live and source.suffix.lower() in IMAGES
    label = f"camera-{time_ns()}" if live else source.name
    folder = args.output / label
    output = folder / ("annotated.jpg" if image else "annotated.mp4")
    report = folder / "counts.csv"
    save = not args.no_save and (not live or args.record)
    show = args.show or (live and not args.record)
    if save:
        if not live and (source.resolve() == output.resolve() or source.resolve() == report.resolve()):
            raise ValueError("Choose another output folder to protect your source.")
        folder.mkdir(exist_ok=True, parents=True)
        if output.exists() or (not image and report.exists()):
            if not args.overwrite:
                print(f"Bỏ qua {label}: đã có kết quả. Dùng --overwrite để ghi lại.")
                return True
    if image:
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError(f"Ảnh không đọc được: {source}")
        annotated, counts = detect(model, frame, classes, args)
        print(label, dict(counts))
        if save:
            save_image(output, annotated)
        if show:
            cv2.imshow("Vehicles", annotated)
            cv2.waitKey(0)
        return True

    with ExitStack() as resources:
        cap = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise OSError(f"Không thể mở nguồn {label}")
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 25.0
        writer = None
        frames = 0
        totals = Counter()
        start = perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                if not frames:
                    raise OSError(f"Không đọc được khung hình từ {label}")
                break
            annotated, counts = detect(model, frame, classes, args)
            totals.update(counts)
            if save:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             source_fps, size)
                    resources.callback(writer.release)
                    if not writer.isOpened():
                        raise OSError(f"Không tạo được video: {output}")
                    stream = resources.enter_context(report.open("w", newline="", encoding="utf-8"))
                    table = csv.writer(stream)
                    table.writerow(["frame", "total", "density", *classes.values()])
                writer.write(annotated)
                n = sum(counts.values())
                table.writerow([frames, n, density(n), *(counts[c] for c in classes.values())])
            frames += 1
            if show:
                cv2.imshow("Vehicles", annotated)
                key = cv2.waitKey(1) & 255
                if key == ord("p"):
                    key = cv2.waitKey(0) & 255
                if key in (27, ord("q")):
                    return False
                if key == ord("s"):
                    args.output.mkdir(exist_ok=True, parents=True)
                    save_image(args.output / f"snapshot-{time_ns()}.jpg", annotated)
                if live and ord("0") <= key <= ord("9") and not save:
                    replacement = cv2.VideoCapture(key - ord("0"))
                    if replacement.isOpened():
                        cap.release()
                        cap = replacement
                        resources.callback(cap.release)
                    else:
                        replacement.release()
        elapsed = perf_counter() - start
        print(f"{label}: {frames} frames, {frames / elapsed:.2f} FPS, detections={dict(totals)}")
    return True

def local_model(run=None):
    """Resolve training outputs from the repository and older script-local runs."""
    for name in ([run] if run else ["vehicle_detection", "train", "bdd100k_train"]):
        for base in (ROOT, Path(__file__).parent):
            path = base / "runs" / "detect" / name / "weights" / "best.pt"
            if path.is_file():
                return path
    if run:
        return ROOT / "runs" / "detect" / run / "weights" / "best.pt"
    return "yolov8n.pt"


def main(default_source=None, default_model="yolov8s.pt", default_scope="road",
         preview=False):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=default_source is None)
    inputs.add_argument("--source", help="Image, video, directory, webcam index or RTSP URL")
    inputs.add_argument("--video", help="File path or filename under test_files/")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--scope", choices=["road", "transport", "all"], default=default_scope)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", help="cpu or CUDA device number")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "vehicles")
    parser.add_argument("--show", action="store_true", default=preview)
    parser.add_argument("--overwrite", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-save", action="store_true")
    mode.add_argument("--record", action="store_true", help="Save a live stream")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or args.imgsz <= 0:
        parser.error("Expected 0 <= conf <= 1 and imgsz > 0.")
    source = args.source or args.video or default_source
    if args.video and not Path(args.video).exists():
        source = ROOT / "test_files" / args.video
    if not source:
        parser.error("A source is required.")
    if args.no_save:
        args.show = True
    try:
        sources = get_sources(str(source))
        from ultralytics import YOLO
        model = YOLO(str(args.model))
        classes = select_classes(model.names, args.scope)
        for item in sources:
            if not run_source(model, item, classes, args):
                break
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    finally:
        if args.show or (str(source).isdecimal() or "://" in str(source)) and not args.record:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
