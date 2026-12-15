"""Decoding and NMS in plain numpy.

I kept this out of the ONNX graph on purpose. Every variant (FP32, FP16, INT8, pruned)
then shares exactly the same post-processing, so differences in accuracy come from the
network and nothing else. It also means the timing of NMS can be reported separately.
"""

from __future__ import annotations

import numpy as np

from .data import LetterboxMeta


def xywh2xyxy(b: np.ndarray) -> np.ndarray:
    out = np.empty_like(b)
    half_w, half_h = b[:, 2] / 2, b[:, 3] / 2
    out[:, 0] = b[:, 0] - half_w
    out[:, 1] = b[:, 1] - half_h
    out[:, 2] = b[:, 0] + half_w
    out[:, 3] = b[:, 1] + half_h
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Greedy NMS. Returns kept indices sorted by score (descending)."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.array(keep, np.int64)


def batched_nms(boxes, scores, classes, iou_thres):
    """Class-aware NMS using the usual coordinate-offset trick."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    offset = classes.astype(np.float32)[:, None] * (boxes.max() + 1.0)
    return nms(boxes + offset, scores, iou_thres)


def postprocess(raw: np.ndarray, meta: LetterboxMeta, conf_thres: float = 0.001,
                iou_thres: float = 0.7, max_det: int = 300,
                class_ids: np.ndarray | None = None):
    """Turn raw YOLOv8 output into boxes in original image pixels.

    raw: (4 + nc, A) or (1, 4 + nc, A). Rows 0-3 are cx, cy, w, h in letterbox pixels,
    the rest are per-class scores that already went through a sigmoid.
    class_ids: if given, only these model classes are kept and the returned class
    index is the position in class_ids (so VOC index when using voc_to_coco_ids).

    Returns (boxes xyxy float32 (N,4), scores (N,), classes (N,)).
    """
    if raw.ndim == 3:
        raw = raw[0]
    raw = raw.astype(np.float32, copy=False)
    cls_scores = raw[4:]
    if class_ids is not None:
        cls_scores = cls_scores[class_ids]
    # one label per anchor (best class), same as the ultralytics default multi_label=False
    cls = cls_scores.argmax(0)
    conf = cls_scores[cls, np.arange(cls_scores.shape[1])]
    m = conf > conf_thres
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    boxes = xywh2xyxy(raw[:4, m].T)
    conf, cls = conf[m], cls[m]
    # cap the candidates before NMS, otherwise a badly calibrated model with thousands
    # of low-confidence boxes makes NMS quadratic
    if len(conf) > 30000:
        top = conf.argpartition(-30000)[-30000:]
        boxes, conf, cls = boxes[top], conf[top], cls[top]
    keep = batched_nms(boxes, conf, cls, iou_thres)[:max_det]
    boxes, conf, cls = boxes[keep], conf[keep], cls[keep]

    # undo the letterbox
    left, top = meta.pad
    boxes[:, [0, 2]] -= left
    boxes[:, [1, 3]] -= top
    boxes /= meta.scale
    h, w = meta.orig_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes.astype(np.float32), conf.astype(np.float32), cls.astype(np.int64)
