"""Small helpers shared by the scripts: cached evaluation and result tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .data import load_voc
from .evaluate import evaluate, fmt
from .runtime import OrtModel, file_size_mb

RESULTS = Path("results")
_samples_cache = {}


def voc_test(data_root: str = "data", limit: int | None = None):
    key = (data_root, limit)
    if key not in _samples_cache:
        _samples_cache[key] = load_voc(data_root, "2007", "test", limit=limit, seed=0 if limit else None)
    return _samples_cache[key]


def eval_onnx(onnx_path, name: str, data_root: str = "data", threads: int = 2,
              force: bool = False, limit: int | None = None) -> dict:
    """Evaluate once and cache to results/eval/<name>.json."""
    out = RESULTS / "eval" / f"{name}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    res = evaluate(OrtModel(onnx_path, threads=threads), voc_test(data_root, limit))
    res["name"] = name
    res["onnx"] = str(onnx_path)
    res["size_mb"] = file_size_mb(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"{name:40s} {fmt(res)}")
    return res


def write_csv(rows: list[dict], path, columns: list[str]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
