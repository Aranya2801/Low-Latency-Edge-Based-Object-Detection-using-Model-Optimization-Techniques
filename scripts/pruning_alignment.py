"""Latency of pruned models with and without channel rounding (no training involved).

Accuracy is irrelevant here, only shapes matter, so the models are not recovered.
Run on an otherwise idle machine. Each config is timed in several interleaved rounds and
the median over rounds is reported, with the spread between rounds.

    python scripts/pruning_alignment.py
"""

import argparse
import random
import tempfile
from pathlib import Path

import numpy as np

from edgedet.bench import time_model
from edgedet.experiment import write_csv
from edgedet.export import export_onnx, load_ultralytics
from edgedet.prune import count_macs, count_params, prune_yolov8
from edgedet.quantize import to_int8_static
from edgedet.runtime import OrtModel

CONFIGS = [  # ratio, round_to, protect_stem
    (0.0, None, 0),
    (0.10, None, 0), (0.10, 8, 0), (0.10, 8, 3),
    (0.25, None, 0), (0.25, 8, 0), (0.25, 8, 3),
    (0.50, None, 0), (0.50, 8, 3),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()

    base = load_ultralytics(a.weights)
    pool = sorted((Path(a.data) / "VOCdevkit" / "VOC2007" / "JPEGImages").glob("*.jpg"))
    calib = random.Random(0).sample(pool, 16)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for k, (ratio, rt, stem) in enumerate(CONFIGS):
            m = base if ratio == 0 else prune_yolov8(base, ratio, round_to=rt, protect_stem=stem)
            f32 = Path(tmp) / f"m{k}.onnx"
            export_onnx(m, f32, 640)
            i8 = to_int8_static(f32, Path(tmp) / f"m{k}_int8.onnx", calib, 640, method="percentile")
            files.append((f32, i8))
            rows.append({"ratio": ratio, "round_to": rt or 1, "protect_stem": stem,
                         "params_M": count_params(m) / 1e6, "gmacs": count_macs(m) / 1e9,
                         "fp32": [], "int8": []})
        # Interleave the configs and repeat: the VM drifts over minutes, and timing the
        # configs one after another once put that drift straight into the comparison.
        for r in range(a.rounds):
            for row, (f32, i8) in zip(rows, files):
                row["fp32"].append(time_model(OrtModel(f32, threads=a.threads), x, 20, 100)["median_ms"])
                row["int8"].append(time_model(OrtModel(i8, threads=a.threads), x, 20, 100)["median_ms"])
            print(f"round {r + 1}/{a.rounds} done", flush=True)
    for row in rows:
        f, i = row.pop("fp32"), row.pop("int8")
        row.update({"fp32_ms": float(np.median(f)), "int8_ms": float(np.median(i)),
                    "fp32_spread_ms": max(f) - min(f), "int8_spread_ms": max(i) - min(i)})
        print(row)
    write_csv(rows, "results/pruning_alignment.csv", list(rows[0]))


if __name__ == "__main__":
    main()
