import numpy as np
import pytest

from edgedet.metrics import DetectionEvaluator, _ap_101, _ap_all_points, box_iou


def test_box_iou_basic():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    iou = box_iou(a, b)[0]
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(50 / 150)
    assert iou[2] == 0


def test_perfect_predictions_give_ap_one():
    ev = DetectionEvaluator(2)
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], np.float32)
    ev.add(gt.copy(), np.array([0.9, 0.8]), np.array([0, 1]), gt, np.array([0, 1]))
    r = ev.summarize()
    assert r["mAP50"] == pytest.approx(1.0)
    assert r["mAP50_95"] == pytest.approx(1.0)


def test_false_positive_ranked_first_halves_precision():
    ev = DetectionEvaluator(1, interp="all")
    gt = np.array([[0, 0, 10, 10]], np.float32)
    preds = np.array([[50, 50, 60, 60], [0, 0, 10, 10]], np.float32)
    ev.add(preds, np.array([0.9, 0.5]), np.array([0, 0]), gt, np.array([0]))
    # recall reaches 1 at precision 0.5
    assert ev.summarize()["mAP50"] == pytest.approx(0.5)


def test_duplicate_detection_is_fp():
    ev = DetectionEvaluator(1, interp="all")
    gt = np.array([[0, 0, 10, 10]], np.float32)
    preds = np.array([[0, 0, 10, 10], [0, 0, 10, 9.5]], np.float32)
    ev.add(preds, np.array([0.9, 0.8]), np.array([0, 0]), gt, np.array([0]))
    # the TP comes first, so the duplicate does not hurt AP
    assert ev.summarize()["mAP50"] == pytest.approx(1.0)


def test_difficult_objects_are_ignored():
    gt = np.array([[0, 0, 10, 10], [30, 30, 40, 40]], np.float32)
    labels = np.array([0, 0])
    difficult = np.array([False, True])

    # detecting only the easy object is a perfect score
    ev = DetectionEvaluator(1)
    ev.add(gt[:1].copy(), np.array([0.9]), np.array([0]), gt, labels, difficult)
    assert ev.summarize()["mAP50"] == pytest.approx(1.0)

    # a high-scoring hit on the difficult object is neither TP nor FP
    ev = DetectionEvaluator(1)
    ev.add(gt[[1, 0]].copy(), np.array([0.95, 0.9]), np.array([0, 0]), gt, labels, difficult)
    assert ev.summarize()["mAP50"] == pytest.approx(1.0)


def test_class_without_gt_is_skipped():
    ev = DetectionEvaluator(3)
    gt = np.array([[0, 0, 10, 10]], np.float32)
    # a stray prediction for class 2, which has no ground truth anywhere
    preds = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    ev.add(preds, np.array([0.9, 0.9]), np.array([0, 2]), gt, np.array([0]))
    r = ev.summarize()
    assert r["ap50_per_class"][1] is None
    assert r["ap50_per_class"][2] is None
    assert r["mAP50"] == pytest.approx(1.0)


def test_iou_threshold_sweep():
    # IoU with gt is exactly 0.8, so the box is a TP for thresholds 0.50..0.80 (7 of 10)
    ev = DetectionEvaluator(1)
    gt = np.array([[0, 0, 100, 100]], np.float32)
    pred = np.array([[0, 0, 100, 80]], np.float32)
    ev.add(pred, np.array([0.9]), np.array([0]), gt, np.array([0]))
    assert ev.summarize()["mAP50_95"] == pytest.approx(0.7)


def test_ap_interpolations_agree_on_step_curve():
    rec = np.array([0.5, 1.0])
    prec = np.array([1.0, 0.5])
    assert _ap_all_points(rec, prec) == pytest.approx(0.75)
    # 101 point: 51 points at precision 1 (r <= 0.5), 50 at 0.5
    assert _ap_101(rec, prec) == pytest.approx((51 * 1.0 + 50 * 0.5) / 101)
