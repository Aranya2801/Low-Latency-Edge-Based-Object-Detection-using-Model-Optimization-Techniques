"""Thin wrappers so ONNX Runtime and PyTorch models can be called the same way."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

_OPT_LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


class OrtModel:
    def __init__(self, path: str | Path, threads: int = 0, opt_level: str = "all"):
        so = ort.SessionOptions()
        so.graph_optimization_level = _OPT_LEVELS[opt_level]
        # 0 lets ORT pick; for the latency tables I always pin it explicitly
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        self.output_name = self.session.get_outputs()[0].name

    @property
    def imgsz(self) -> int:
        return int(self.input_shape[-1])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.dtype != self.input_dtype:
            x = x.astype(self.input_dtype)
        return self.session.run([self.output_name], {self.input_name: x})[0]


class TorchModel:
    """Runs an Ultralytics DetectionModel in eval mode and returns the decoded tensor."""

    def __init__(self, model: torch.nn.Module, imgsz: int = 640, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.model = model.float().eval()
        self._imgsz = imgsz

    @property
    def imgsz(self) -> int:
        return self._imgsz

    @torch.inference_mode()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = self.model(torch.from_numpy(x))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.numpy()


def file_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / 2**20
