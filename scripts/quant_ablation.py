"""Experiment 1: which post-training quantization settings work for YOLOv8n?

Builds every variant from the same FP32 ONNX export, then evaluates each on the full
VOC2007 test set. Output: results/quant_ablation.csv

    python scripts/quant_ablation.py --weights weights/yolov8n.pt
"""

import argparse
from pathlib import Path

from edgedet.experiment import eval_onnx, write_csv
from edgedet.export import export_onnx, load_ultralytics
from edgedet.quantize import count_quantized, to_fp16, to_int8_dynamic, to_int8_static

# name, kind, kwargs. "calib" is the number of calibration images.
VARIANTS = [
    ("fp32", "fp32", {}),
    ("fp16", "fp16", {}),
    ("int8_dynamic", "dynamic", {}),
    ("int8_tensor_minmax_decode", "static", dict(per_channel=False, method="minmax", exclude="decode")),
]
# how much of the Detect head stays in float (see quantize.head_nodes)
for _ex in ("none", "concat", "boxmath", "dfl", "decode", "head"):
    VARIANTS.append((f"int8_channel_minmax_{_ex}", "static", dict(per_channel=True, method="minmax", exclude=_ex)))
# The histogram calibrators keep every activation of every calibration image in memory,
# about 260 MB per image at 640x640 for YOLOv8n. 128 images (and even 32) got the process
# killed on my 8 GB machine, so they use 16. Compare them with the minmax calib16 row.
VARIANTS += [
    ("int8_channel_entropy_decode", "static", dict(per_channel=True, method="entropy", exclude="decode", calib=16)),
    ("int8_channel_pct99999_decode", "static", dict(per_channel=True, method="percentile", exclude="decode", percentile=99.999, calib=16)),
    ("int8_channel_pct9999_decode", "static", dict(per_channel=True, method="percentile", exclude="decode", percentile=99.99, calib=16)),
]
CALIB_SWEEP = [8, 16, 32, 128, 512]  # run on the per-channel / minmax / decode setting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--calib", type=int, default=128)
    ap.add_argument("--skip-calib-sweep", action="store_true")
    a = ap.parse_args()

    tag = Path(a.weights).stem
    out = Path(a.models) / "quant"
    out.mkdir(parents=True, exist_ok=True)
    fp32 = Path(a.models) / f"{tag}_{a.imgsz}_fp32.onnx"
    if not fp32.exists():
        export_onnx(load_ultralytics(a.weights), fp32, a.imgsz)

    # calibration images come from VOC2007 trainval, never from test
    voc_jpgs = Path(a.data) / "VOCdevkit" / "VOC2007" / "JPEGImages"
    trainval = (Path(a.data) / "VOCdevkit" / "VOC2007" / "ImageSets" / "Main" / "trainval.txt").read_text().split()
    pool = [voc_jpgs / f"{i}.jpg" for i in trainval]

    def calib_set(n):
        import random
        return sorted(random.Random(0).sample(pool, n))

    rows = []
    for name, kind, kw in VARIANTS:
        kw = dict(kw)
        n_calib = kw.pop("calib", a.calib)
        path = out / f"{tag}_{a.imgsz}_{name}.onnx"
        if not path.exists():
            if kind == "fp32":
                path = fp32
            elif kind == "fp16":
                to_fp16(fp32, path)
            elif kind == "dynamic":
                to_int8_dynamic(fp32, path)
            else:
                to_int8_static(fp32, path, calib_set(n_calib), a.imgsz, **kw)
        res = eval_onnx(path, f"quant/{tag}_{a.imgsz}_{name}", a.data)
        rows.append({"variant": name, "calib_images": n_calib if kind == "static" else "",
                     "mAP50": res["mAP50"], "mAP50_95": res["mAP50_95"], "mAP75": res["mAP75"],
                     "size_mb": res["size_mb"], **count_quantized(path)})

    if not a.skip_calib_sweep:
        best = dict(per_channel=True, method="minmax", exclude="decode")
        for n in CALIB_SWEEP:
            if n == a.calib:
                continue
            name = f"int8_channel_minmax_decode_calib{n}"
            path = out / f"{tag}_{a.imgsz}_{name}.onnx"
            if not path.exists():
                to_int8_static(fp32, path, calib_set(n), a.imgsz, **best)
            res = eval_onnx(path, f"quant/{tag}_{a.imgsz}_{name}", a.data)
            rows.append({"variant": name, "calib_images": n, "mAP50": res["mAP50"],
                         "mAP50_95": res["mAP50_95"], "mAP75": res["mAP75"], "size_mb": res["size_mb"],
                         **count_quantized(path)})

    write_csv(rows, f"results/quant_ablation_{tag}.csv",
              ["variant", "calib_images", "mAP50", "mAP50_95", "mAP75", "size_mb",
               "nodes", "QuantizeLinear", "DequantizeLinear", "ConvInteger", "Cast"])


if __name__ == "__main__":
    main()
