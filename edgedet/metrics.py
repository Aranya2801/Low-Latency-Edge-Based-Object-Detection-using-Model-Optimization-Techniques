"""Detection mAP.

Matching follows pycocotools (greedy by score, best IoU wins, ignored ground truth can
absorb any number of detections). VOC "difficult" objects are treated the way COCO
treats crowd boxes: a detection that lands on one is neither a TP nor an FP, and they
do not count towards recall.

scripts/check_evaluator.py compares this against pycocotools on COCO128 with the same
predictions; they agree to floating point precision (results/evaluator_check.json).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def _match(iou: np.ndarray, ignore: np.ndarray, thresholds: np.ndarray):
    """Greedy matching for one image and one class.

    iou: (P, G) with predictions already sorted by score, descending.
    ignore: (G,) bool.
    Returns tp (P, T) and pred_ignored (P, T).
    """
    P, G = iou.shape
    T = len(thresholds)
    tp = np.zeros((P, T), bool)
    pign = np.zeros((P, T), bool)
    if P == 0 or G == 0:
        return tp, pign
    # non-ignored gts first, like pycocotools
    g_order = np.argsort(ignore, kind="stable")
    iou = iou[:, g_order]
    ignore = ignore[g_order]
    # anything that never reaches the lowest threshold is an FP at every threshold
    candidates = np.nonzero(iou.max(1) >= thresholds.min())[0]
    for ti, t in enumerate(thresholds):
        taken = np.zeros(G, bool)
        for p in candidates:
            best, best_iou = -1, min(t, 1 - 1e-10)
            for g in range(G):
                if taken[g] and not ignore[g]:
                    continue
                # already have a real match and only ignored gts remain
                if best > -1 and not ignore[best] and ignore[g]:
                    break
                if iou[p, g] < best_iou:
                    continue
                best_iou, best = iou[p, g], g
            if best == -1:
                continue
            taken[best] = True
            if ignore[best]:
                pign[p, ti] = True
            else:
                tp[p, ti] = True
    return tp, pign


def _ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point interpolated AP."""
    if len(recall) == 0:
        return 0.0
    pr = np.maximum.accumulate(precision[::-1])[::-1]
    rec_thr = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_thr, side="left")
    q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
    return float(q.mean())


def _ap_all_points(recall: np.ndarray, precision: np.ndarray) -> float:
    """VOC2010+ area under the interpolated PR curve."""
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


class DetectionEvaluator:
    """Accumulate predictions image by image, then call summarize()."""

    def __init__(self, num_classes: int, thresholds: np.ndarray = IOU_THRESHOLDS,
                 interp: str = "coco101"):
        self.nc = num_classes
        self.thr = np.asarray(thresholds, np.float64)
        self.interp = interp
        self.scores = defaultdict(list)
        self.tp = defaultdict(list)
        self.ign = defaultdict(list)
        self.npos = np.zeros(num_classes, np.int64)
        self.n_images = 0

    def add(self, pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, gt_ignore=None):
        if gt_ignore is None:
            gt_ignore = np.zeros(len(gt_cls), bool)
        self.n_images += 1
        for c in np.union1d(np.unique(pred_cls), np.unique(gt_cls)):
            c = int(c)
            pm = pred_cls == c
            gm = gt_cls == c
            self.npos[c] += int((~gt_ignore[gm]).sum())
            if not pm.any():
                continue
            s = pred_scores[pm]
            order = np.argsort(-s, kind="mergesort")
            s = s[order]
            iou = box_iou(pred_boxes[pm][order], gt_boxes[gm])
            tp, ign = _match(iou, gt_ignore[gm], self.thr)
            self.scores[c].append(s)
            self.tp[c].append(tp)
            self.ign[c].append(ign)

    def summarize(self) -> dict:
        T = len(self.thr)
        ap = np.full((self.nc, T), np.nan)
        ap_fn = _ap_101 if self.interp == "coco101" else _ap_all_points
        for c in range(self.nc):
            if self.npos[c] == 0:
                continue
            if not self.scores[c]:
                ap[c] = 0.0
                continue
            s = np.concatenate(self.scores[c])
            tp = np.concatenate(self.tp[c])
            ign = np.concatenate(self.ign[c])
            order = np.argsort(-s, kind="mergesort")
            tp, ign = tp[order], ign[order]
            for ti in range(T):
                keep = ~ign[:, ti]
                t = tp[keep, ti]
                ctp = np.cumsum(t)
                cfp = np.cumsum(~t)
                rec = ctp / self.npos[c]
                prec = ctp / np.maximum(ctp + cfp, np.finfo(np.float64).eps)
                ap[c, ti] = ap_fn(rec, prec)
        valid = ~np.isnan(ap[:, 0])
        i50 = int(np.argmin(np.abs(self.thr - 0.5)))
        i75 = int(np.argmin(np.abs(self.thr - 0.75)))
        return {
            "mAP50": float(ap[valid, i50].mean()) if valid.any() else 0.0,
            "mAP75": float(ap[valid, i75].mean()) if valid.any() else 0.0,
            "mAP50_95": float(ap[valid].mean()) if valid.any() else 0.0,
            "ap50_per_class": [None if np.isnan(v) else float(v) for v in ap[:, i50]],
            "ap50_95_per_class": [None if np.isnan(r).any() else float(r.mean()) for r in ap],
            "n_images": self.n_images,
            "n_gt": int(self.npos.sum()),
        }
