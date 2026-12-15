"""Experiment 2: input resolution and model size.

Exports YOLOv8n and YOLOv8s at several square input sizes, quantizes each with the
setting chosen in experiment 1, and evaluates all of them on VOC2007 test.

    python scripts/resolution_sweep.py --sizes 320 416 512 640
"""

import argparse
import random
from pathlib import Path

from edgedet.experiment import eval_onnx
from edgedet.export import export_onnx, load_ultralytics
from edgedet.quantize import to_int8_static


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=["weights/yolov8n.pt", "weights/yolov8s.pt"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[320, 416, 512, 640])
    # best setting from experiment 1 (see report, section 4.1)
    ap.add_argument("--exclude", default="decode")
    ap.add_argument("--method", default="percentile")
    ap.add_argument("--calib", type=int, default=16)
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()

    voc = Path(a.data) / "VOCdevkit" / "VOC2007"
    ids = (voc / "ImageSets" / "Main" / "trainval.txt").read_text().split()
    calib = sorted(random.Random(0).sample([voc / "JPEGImages" / f"{i}.jpg" for i in ids], a.calib))

    out = Path(a.models) / "res"
    out.mkdir(parents=True, exist_ok=True)
    for w in a.weights:
        tag = Path(w).stem
        model = None
        for s in a.sizes:
            fp32 = out / f"{tag}_{s}_fp32.onnx"
            if not fp32.exists():
                model = model or load_ultralytics(w)
                export_onnx(model, fp32, s)
            int8 = out / f"{tag}_{s}_int8.onnx"
            if not int8.exists():
                to_int8_static(fp32, int8, calib, s, method=a.method, exclude=a.exclude)
            eval_onnx(fp32, f"res/{tag}_{s}_fp32", a.data)
            eval_onnx(int8, f"res/{tag}_{s}_int8", a.data)


if __name__ == "__main__":
    main()
