"""Latency measurement.

Rules I stuck to for every number in the report:
  - batch size 1, fixed input size, CPU execution provider only
  - intra-op threads pinned (1 and 2), nothing else running on the machine
  - 30 warm-up runs, then 300 timed runs on a real (preprocessed) image
  - report median and p90/p99, not the mean, because the first-percentile tail on a
    shared cloud VM is noisy
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time

import numpy as np
import onnxruntime as ort

from .runtime import OrtModel, file_size_mb


def time_model(model, x: np.ndarray, warmup: int = 30, runs: int = 300) -> dict:
    for _ in range(warmup):
        model(x)
    ts = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        model(x)
        ts[i] = time.perf_counter() - t0
    ts *= 1000
    return {
        "median_ms": float(np.median(ts)),
        "mean_ms": float(ts.mean()),
        "p90_ms": float(np.percentile(ts, 90)),
        "p99_ms": float(np.percentile(ts, 99)),
        "std_ms": float(ts.std()),
        "fps_median": float(1000 / np.median(ts)),
        "runs": runs,
    }


def bench_onnx(path, x: np.ndarray, threads: int, warmup: int = 30, runs: int = 300) -> dict:
    m = OrtModel(path, threads=threads)
    if x.shape[-1] != m.imgsz:
        raise ValueError(f"input {x.shape} does not match model size {m.imgsz}")
    r = time_model(m, x, warmup, runs)
    r.update({"model": str(path), "threads": threads, "size_mb": file_size_mb(path)})
    return r


def environment() -> dict:
    cpu = platform.processor()
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                cpu = line.split(":", 1)[1].strip()
        flags = open("/proc/cpuinfo").read()
        isa = [f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "avx512_fp16")
               if f" {f}" in flags]
    except Exception:
        isa = []
    return {
        "cpu": cpu,
        "isa": isa,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "os": platform.platform(),
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
