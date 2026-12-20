"""Build the two models used by the browser demo in docs/.

YOLOv8n at 416 px, FP32 and static INT8 (per-channel, MinMax, decode kept in float,
128 calibration images from VOC2007 trainval). Same settings as the YOLOv8n 416 INT8
row in the README table.

    python scripts/export_demo.py
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from edgedet.export import export_onnx, load_ultralytics
from edgedet.quantize import to_int8_static


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="docs/models")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--calib", type=int, default=128)
    a = ap.parse_args()

    voc = Path(a.data) / "VOCdevkit" / "VOC2007"
    ids = (voc / "ImageSets" / "Main" / "trainval.txt").read_text().split()
    pool = [voc / "JPEGImages" / f"{i}.jpg" for i in ids]
    calib = sorted(random.Random(0).sample(pool, a.calib))

    out = Path(a.out)
    fp32 = export_onnx(load_ultralytics(a.weights), out / f"yolov8n_{a.imgsz}_fp32.onnx", a.imgsz)
    int8 = to_int8_static(fp32, out / f"yolov8n_{a.imgsz}_int8.onnx", calib, a.imgsz,
                          per_channel=True, method="minmax", exclude="decode")
    for p in (fp32, int8):
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
