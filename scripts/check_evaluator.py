"""Sanity check: my mAP code vs pycocotools on the same predictions.

Runs the FP32 ONNX model on COCO128 (all 80 classes), converts labels and predictions
to COCO json, and scores them both ways. If the two disagree, every other number in
this repo is suspect, so this runs first.

    python scripts/check_evaluator.py --onnx models/yolov8n_640_fp32.onnx --coco128 data/coco128
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgedet.data import preprocess, read_image
from edgedet.metrics import DetectionEvaluator
from edgedet.postprocess import postprocess
from edgedet.runtime import OrtModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--coco128", required=True)
    ap.add_argument("--out", default="results/evaluator_check.json")
    a = ap.parse_args()

    model = OrtModel(a.onnx)
    root = Path(a.coco128)
    images = sorted((root / "images" / "train2017").glob("*.jpg"))

    gt_json = {"images": [], "annotations": [], "categories": [{"id": i} for i in range(80)]}
    dets = []
    ev = DetectionEvaluator(80)
    ann_id = 1
    for img_id, p in enumerate(images):
        img = read_image(p)
        h, w = img.shape[:2]
        gt_json["images"].append({"id": img_id, "width": w, "height": h})
        lab = root / "labels" / "train2017" / (p.stem + ".txt")
        rows = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        cls = rows[:, 0].astype(np.int64)
        cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        gtb = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32)
        for b, c in zip(gtb, cls):
            gt_json["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": int(c),
                "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 0,
            })
            ann_id += 1
        x, meta = preprocess(img, model.imgsz)
        # max_det=100 because COCOeval only looks at the top 100 per image
        boxes, scores, pcls = postprocess(model(x), meta, max_det=100)
        ev.add(boxes, scores, pcls, gtb, cls)
        for b, s, c in zip(boxes, scores, pcls):
            dets.append({"image_id": img_id, "category_id": int(c), "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})

    mine = ev.summarize()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_json
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)
        e = COCOeval(coco_gt, coco_dt, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    ref = {"mAP50_95": float(e.stats[0]), "mAP50": float(e.stats[1]), "mAP75": float(e.stats[2])}
    out = {
        "images": len(images),
        "edgedet": {k: mine[k] for k in ("mAP50_95", "mAP50", "mAP75")},
        "pycocotools": ref,
        "abs_diff": {k: abs(mine[k] - ref[k]) for k in ref},
    }
    print(json.dumps(out, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
