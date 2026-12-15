from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from vehicle_classification import detect
from vehicle_classification.convert_bdd100k_to_yolo import convert_box, convert_split


@pytest.mark.parametrize("count,expected", [(0, "low"), (5, "low"), (6, "moderate"),
                                             (10, "moderate"), (11, "high")])
def test_density(count, expected):
    assert detect.density(count) == expected


def test_filter_by_name_not_class_index():
    names = {0: "Bus", 1: "Car", 2: "train", 3: "person"}
    assert detect.select_classes(names, "road") == {0: "Bus", 1: "Car"}
    assert detect.select_classes(names, "transport")[2] == "train"
    assert detect.select_classes(names, "all") == names
    with pytest.raises(ValueError):
        detect.select_classes({0: "person"}, "road")


def test_sources(tmp_path):
    for name in ("b.MOV", "a.mp4", "readme.txt", "still.jpg"):
        (tmp_path / name).touch()
    assert [p.name for p in detect.get_sources(str(tmp_path))] == ["a.mp4", "b.MOV"]
    assert detect.get_sources("0") == [0]
    assert detect.get_sources("rtsp://example.org/camera") == ["rtsp://example.org/camera"]


def test_overlay_4k_uses_only_the_header(monkeypatch):
    sizes = []
    original = cv2.addWeighted

    def measure(panel, *args):
        sizes.append(panel.nbytes)
        return original(panel, *args)

    monkeypatch.setattr(cv2, "addWeighted", measure)
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    assert detect.overlay(frame, Counter(detect.ROAD), 4) is frame
    assert sizes == [1_958_400]
    assert 100 * (1 - sizes[0] / frame.nbytes) == pytest.approx(92.13, abs=0.01)
    assert frame[:170].any() and not frame[170:].any()


def test_box_conversion_clips_and_normalizes():
    label = {"category": "car", "box2d": dict(x1=-5, x2=50, y1=0, y2=100)}
    assert convert_box(label, 100, 100) == "1 0.250000 0.500000 0.500000 1.000000"
    for x in [0, -1, float("nan"), float("inf")]:
        label["box2d"]["x2"] = x
        assert convert_box(label, 100, 100) is None


def test_split_never_imports_images_from_another_split(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    train.mkdir()
    val.mkdir()
    Image.new("RGB", (20, 10)).save(val / "only_val.jpg")
    source = tmp_path / "train.json"
    source.write_text('[{"name":"only_val.jpg","labels":[]}]')
    with pytest.raises(ValueError):
        convert_split(source, train, tmp_path / "output")
    assert not list((tmp_path / "output").glob("*.txt"))


def test_video_exports_one_row_per_frame(tmp_path, monkeypatch):
    source = tmp_path / "traffic.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    args = SimpleNamespace(output=tmp_path / "runs", show=False, no_save=False, record=False, overwrite=False)
    monkeypatch.setattr(detect, "detect", lambda model, f, classes, args: (f, Counter(car=2)))
    detect.run_source(None, source, {2: "car", 7: "truck"}, args)
    lines = (args.output / source.name / "counts.csv").read_text().splitlines()
    assert lines == ["frame,total,density,car,truck", "0,2,low,2,0", "1,2,low,2,0", "2,2,low,2,0"]
    cap = cv2.VideoCapture(str(args.output / source.name / "annotated.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()
