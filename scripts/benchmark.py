"""Latency benchmark for every ONNX model in a folder tree.

Run this alone on the machine. Anything else using the CPU (an evaluation, a browser
tab playing video) shows up directly in the numbers.

    python scripts/benchmark.py models/ --threads 1 2 --out results/latency.csv
"""

import argparse
import time
from pathlib import Path

from edgedet.bench import bench_onnx, environment, save_json
from edgedet.data import preprocess, read_image
from edgedet.experiment import write_csv
from edgedet.postprocess import postprocess
from edgedet.runtime import OrtModel


def end_to_end(path, image, threads, runs=100):
    """Preprocess + inference + NMS at a deployment threshold (conf 0.25)."""
    m = OrtModel(path, threads=threads)
    for _ in range(10):
        x, meta = preprocess(image, m.imgsz)
        postprocess(m(x), meta, conf_thres=0.25, iou_thres=0.45)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        x, meta = preprocess(image, m.imgsz)
        postprocess(m(x), meta, conf_thres=0.25, iou_thres=0.45)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return 1000 * ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--image", default="data/VOCdevkit/VOC2007/JPEGImages/000001.jpg")
    ap.add_argument("--out", default="results/latency.csv")
    a = ap.parse_args()

    files = []
    for r in a.roots:
        p = Path(r)
        files += [p] if p.is_file() else sorted(p.rglob("*.onnx"))
    img = read_image(a.image)
    rows = []
    for f in files:
        for t in a.threads:
            imgsz = OrtModel(f, threads=1).imgsz
            x, _ = preprocess(img, imgsz)
            r = bench_onnx(f, x, threads=t, runs=a.runs)
            r["e2e_median_ms"] = end_to_end(f, img, t)
            r["name"] = str(f)
            r["imgsz"] = imgsz
            rows.append(r)
            print(f"{r['name']:60s} t={t} median {r['median_ms']:7.2f} ms  "
                  f"p99 {r['p99_ms']:7.2f}  e2e {r['e2e_median_ms']:7.2f}  {r['size_mb']:.2f} MB", flush=True)
    write_csv(rows, a.out, ["name", "imgsz", "threads", "median_ms", "p90_ms", "p99_ms", "mean_ms",
                            "std_ms", "fps_median", "e2e_median_ms", "size_mb", "runs"])
    save_json(environment(), Path(a.out).with_name("environment.json"))


if __name__ == "__main__":
    main()
