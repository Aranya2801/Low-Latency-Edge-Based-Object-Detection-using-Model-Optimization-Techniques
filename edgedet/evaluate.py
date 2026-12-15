"""Accuracy evaluation on VOC2007 test."""

from __future__ import annotations

import time

from tqdm import tqdm

from .data import Sample, VOC_CLASSES, preprocess, read_image, voc_to_coco_ids
from .metrics import DetectionEvaluator
from .postprocess import postprocess

# the 80 COCO names in model order, so evaluation does not need the .pt file
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def evaluate(model, samples: list[Sample], imgsz: int | None = None, conf: float = 0.001,
             iou: float = 0.7, max_det: int = 300, progress: bool = True) -> dict:
    """model: OrtModel or TorchModel (anything with __call__ and .imgsz)."""
    imgsz = imgsz or model.imgsz
    class_ids = voc_to_coco_ids(COCO_NAMES)
    ev = DetectionEvaluator(len(VOC_CLASSES))
    t_pre = t_inf = t_post = 0.0
    it = tqdm(samples, desc="eval", leave=False) if progress else samples
    for s in it:
        img = read_image(s.path)
        t0 = time.perf_counter()
        x, meta = preprocess(img, imgsz)
        t1 = time.perf_counter()
        raw = model(x)
        t2 = time.perf_counter()
        b, sc, c = postprocess(raw, meta, conf, iou, max_det, class_ids)
        t3 = time.perf_counter()
        t_pre += t1 - t0
        t_inf += t2 - t1
        t_post += t3 - t2
        ev.add(b, sc, c, s.boxes, s.labels, s.difficult)
    res = ev.summarize()
    n = max(len(samples), 1)
    res["timing_ms"] = {
        "preprocess": 1000 * t_pre / n,
        "inference": 1000 * t_inf / n,
        "postprocess": 1000 * t_post / n,
    }
    res["imgsz"] = imgsz
    return res


def per_class_table(res: dict) -> list[tuple[str, float]]:
    return [(c, a) for c, a in zip(VOC_CLASSES, res["ap50_per_class"])]


def fmt(res: dict) -> str:
    return (f"mAP50={res['mAP50']:.4f} mAP50-95={res['mAP50_95']:.4f} "
            f"({res['n_images']} imgs, infer {res['timing_ms']['inference']:.1f} ms/img)")

