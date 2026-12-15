"""PyTorch -> ONNX.

I export with the TorchScript-based exporter (dynamo=False) because the dynamo exporter
in recent torch versions produced a graph that ORT's quantizer could not shape-infer
for the Detect head. The graph is then cleaned up with onnxslim.
"""

from __future__ import annotations

import copy
from pathlib import Path

import onnx
import torch
from torch import nn


class _ExportWrapper(nn.Module):
    """Keep only the decoded (1, 4 + nc, A) tensor."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, (tuple, list)) else out


def load_ultralytics(weights: str | Path) -> nn.Module:
    """Load a DetectionModel from an Ultralytics .pt checkpoint (pruned ones included)."""
    from ultralytics.nn.tasks import load_checkpoint

    model, _ = load_checkpoint(str(weights), device="cpu", fuse=False)
    return model.float().eval()


def fuse_for_inference(model: nn.Module) -> nn.Module:
    """Fold BatchNorm into the preceding conv. ORT would do it too, but doing it here keeps
    the FP32 PyTorch baseline comparable with the ONNX one."""
    if hasattr(model, "fuse"):
        model = model.fuse(verbose=False)
    return model.eval()


def export_onnx(model: nn.Module, out_path: str | Path, imgsz: int = 640, opset: int = 17,
                simplify: bool = True) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # work on a copy: fusing is in-place, and the pruning script keeps training the
    # same model object after exporting it
    model = fuse_for_inference(copy.deepcopy(model).float().eval())
    for p in model.parameters():
        p.requires_grad_(False)
    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad():
        model(x)  # builds the anchor grid for this input size
        torch.onnx.export(
            _ExportWrapper(model).eval(), x, str(out_path),
            input_names=["images"], output_names=["output0"],
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    m = onnx.load(str(out_path))
    if simplify:
        import onnxslim

        m = onnxslim.slim(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return out_path


def detect_prefix(onnx_path: str | Path) -> str:
    """Name prefix of the Detect head nodes, e.g. '/model/model.22/'.

    Node names look like /model/model.22/cv2.0/... because of the export wrapper.
    """
    g = onnx.load(str(onnx_path)).graph
    best = None
    for n in g.node:
        parts = n.name.split("/")
        for i, p in enumerate(parts):
            if p.startswith("model.") and p[6:].isdigit():
                k = int(p[6:])
                if best is None or k > best[0]:
                    best = (k, "/".join(parts[: i + 1]) + "/")
                break
    if best is None:
        raise ValueError(f"could not find the Detect head in {onnx_path}")
    return best[1]
