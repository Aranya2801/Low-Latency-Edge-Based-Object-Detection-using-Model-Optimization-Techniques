"""Dataset loading and preprocessing.

The detectors are COCO-pretrained (80 classes) and I evaluate them on Pascal VOC2007
test. All 20 VOC classes exist in COCO, so the mapping is one-to-one. Predictions for
the other 60 COCO classes are dropped before NMS.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]

# VOC name -> COCO name, only where they differ
_RENAME = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "sofa": "couch",
    "tvmonitor": "tv",
}


def voc_to_coco_ids(coco_names: dict[int, str] | list[str]) -> np.ndarray:
    """Return an array a where a[voc_idx] = coco class index."""
    if isinstance(coco_names, dict):
        lookup = {v: k for k, v in coco_names.items()}
    else:
        lookup = {v: i for i, v in enumerate(coco_names)}
    return np.array([lookup[_RENAME.get(c, c)] for c in VOC_CLASSES], dtype=np.int64)


@dataclass
class Sample:
    image_id: str
    path: Path
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # xyxy, pixels
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # VOC index
    difficult: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def _parse_voc_xml(xml_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    root = ET.parse(xml_path).getroot()
    boxes, labels, diff = [], [], []
    for obj in root.iter("object"):
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        # VOC coords are 1-based and inclusive; shift xmin/ymin so the box covers the
        # same pixels in 0-based continuous coordinates.
        x1 = float(bb.find("xmin").text) - 1
        y1 = float(bb.find("ymin").text) - 1
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        d = obj.find("difficult")
        boxes.append([x1, y1, x2, y2])
        labels.append(VOC_CLASSES.index(name))
        diff.append(d is not None and d.text.strip() == "1")
    return (
        np.array(boxes, np.float32).reshape(-1, 4),
        np.array(labels, np.int64),
        np.array(diff, bool),
    )


def load_voc(root: str | Path, year: str = "2007", split: str = "test",
             limit: int | None = None, seed: int | None = None) -> list[Sample]:
    """Load a VOC split. `root` is the folder that contains VOCdevkit/.

    If `limit` is set, a subset is taken. With a seed the subset is random but fixed,
    without one it is the first `limit` ids in the split file.
    """
    root = Path(root)
    voc = root / "VOCdevkit" / f"VOC{year}" if (root / "VOCdevkit").exists() else root
    ids = (voc / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    if limit is not None and limit < len(ids):
        if seed is not None:
            ids = sorted(random.Random(seed).sample(ids, limit))
        else:
            ids = ids[:limit]
    out = []
    for i in ids:
        b, l, d = _parse_voc_xml(voc / "Annotations" / f"{i}.xml")
        out.append(Sample(i, voc / "JPEGImages" / f"{i}.jpg", b, l, d))
    return out


def list_images(folder: str | Path, limit: int | None = None, seed: int = 0) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)
    if limit is not None and limit < len(files):
        files = sorted(random.Random(seed).sample(files, limit))
    return files


@dataclass
class LetterboxMeta:
    scale: float
    pad: tuple[float, float]  # (left, top)
    orig_shape: tuple[int, int]  # (h, w)


def letterbox(img: np.ndarray, size: int, color: int = 114) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize keeping aspect ratio, then pad to a size x size square.

    Same convention as the Ultralytics val loader with rect=False, so FP32 numbers here
    can be compared with theirs.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (size - nh) / 2, (size - nw) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(color, color, color))
    return img, LetterboxMeta(r, (left, top), (h, w))


def preprocess(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, LetterboxMeta]:
    """BGR uint8 image -> (1, 3, size, size) float32 RGB in [0, 1]."""
    lb, meta = letterbox(img_bgr, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)
    x = np.ascontiguousarray(x, dtype=np.float32) * (1.0 / 255.0)
    return x[None], meta


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img
