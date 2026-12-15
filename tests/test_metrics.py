"""Protect the published comparison against count and threshold errors."""

import json
from pathlib import Path

import pytest
from pycocotools.coco import COCO

from benchmarks.evaluate import evaluate

HERE = Path(__file__).resolve().parents[1] / "benchmarks"


def test_ignore_crowds_and_reject_low_scores():
    gt = COCO()
    gt.dataset = {
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": 3, "name": "car"}],
        "annotations": [
            dict(id=1, image_id=1, category_id=3, bbox=[0, 0, 10, 10], area=100, iscrowd=0),
            dict(id=2, image_id=1, category_id=3, bbox=[20, 0, 10, 10], area=100, iscrowd=1),
            dict(id=3, image_id=2, category_id=3, bbox=[40, 0, 10, 10], area=100, iscrowd=0),
        ],
    }
    gt.createIndex()
    predictions = [dict(image_id=i, category_id=3, bbox=[x, 0, 10, 10], score=score)
                   for i, x, score in [(1, 0, .9), (1, 20, .8), (2, 40, .2), (2, 80, .6)]]
    metrics = evaluate(gt, [1, 2], {"car": 3}, predictions)
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (1, 1, 1)
    assert metrics["F1"] == 0.5


def test_comparison_matches_the_manifest():
    report = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    ids = (HERE / "coco400.txt").read_text().split()
    assert len(ids) == len(set(ids)) == report["images"] == 400
    assert len(report["models"]) == 2
    for row in report["models"]:
        tp, fp, fn = (row[key] for key in ("TP", "FP", "FN"))
        assert tp + fn == sum(report["boxes"].values())
        assert row["precision"] == pytest.approx(tp / (tp + fp), abs=1e-6)
        assert row["recall"] == pytest.approx(tp / (tp + fn), abs=1e-6)
        assert row["F1"] == pytest.approx(2 * tp / (2 * tp + fp + fn), abs=1e-6)
        assert 0 <= row["AP50_95"] <= row["AP50"] <= 1
