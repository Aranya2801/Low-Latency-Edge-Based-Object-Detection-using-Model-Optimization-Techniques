"""FP16 conversion and INT8 quantization with ONNX Runtime.

Static INT8 uses QDQ format with uint8 activations and int8 weights (U8S8), which is
what ORT's x86 kernels are tuned for (VNNI / AMX).

The Detect head needs special care. Its last op concatenates box coordinates (up to the
input size, e.g. 0..640) with class probabilities (0..1) into one tensor. A single uint8
scale for that Concat has a step of ~2.5, so every class score rounds to zero and the
fully quantized model detects nothing. quantize_static(..., exclude="decode") keeps the
decode part in float; report section 4.1 compares the options.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .data import preprocess, read_image
from .export import detect_prefix


def to_fp16(src: str | Path, dst: str | Path) -> Path:
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    # keep_io_types: inputs/outputs stay float32 so the same pre/post code works
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    # The converter leaves stale float32 value_info around the Resize ops in the neck,
    # and ORT then refuses to load the model. Dropping value_info lets ORT re-infer it.
    del m16.graph.value_info[:]
    onnx.save(m16, str(dst))
    return Path(dst)


def to_int8_dynamic(src: str | Path, dst: str | Path) -> Path:
    """Weight-only INT8, activations quantized on the fly. Mostly here as a reference point:
    on CPU, ORT runs these convs as ConvInteger which is slow."""
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
    return Path(dst)


class ImageFolderReader(CalibrationDataReader):
    def __init__(self, image_paths: list[Path], imgsz: int, input_name: str = "images"):
        # absolute paths: quantize_static runs with cwd set to a temp folder
        self.paths = [Path(p).resolve() for p in image_paths]
        self.imgsz = imgsz
        self.input_name = input_name
        self._it = iter(self.paths)

    def get_next(self):
        p = next(self._it, None)
        if p is None:
            return None
        x, _ = preprocess(read_image(p), self.imgsz)
        return {self.input_name: x}

    def rewind(self):
        self._it = iter(self.paths)


_BOX_MATH = re.compile(r"^(Slice|Sub|Add|Div|Mul)(_\d+)?$|^Concat_[23]$")


def head_nodes(onnx_path: str | Path, which: str) -> list[str]:
    """Node names to keep in float, from least to most.

    which:
      'none'    -> quantize everything
      'concat'  -> only the final Concat that joins boxes and class scores
      'boxmath' -> the anchor/stride arithmetic after the DFL conv, plus the final concat
      'dfl'     -> 'boxmath' plus the DFL softmax and its 1x1 conv
      'decode'  -> everything after the cv2/cv3 conv branches (DFL softmax and conv,
                   sigmoid, anchor math, concats)
      'head'    -> the whole Detect module, conv branches included
    """
    if which == "none":
        return []
    g = onnx.load(str(onnx_path)).graph
    prefix = detect_prefix(onnx_path)
    names = []
    for n in g.node:
        if not n.name.startswith(prefix):
            continue
        rel = n.name[len(prefix):]
        branch = rel.startswith("cv2.") or rel.startswith("cv3.")
        if which == "head":
            keep = True
        elif which == "decode":
            keep = not branch
        elif which == "boxmath":
            keep = not branch and bool(_BOX_MATH.match(rel))
        elif which == "dfl":
            keep = not branch and (bool(_BOX_MATH.match(rel)) or rel.startswith("dfl/"))
        elif which == "concat":
            keep = rel == "Concat_3"
        else:
            raise ValueError(which)
        if keep:
            names.append(n.name)
    return names


_CALIB = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}


def to_int8_static(src: str | Path, dst: str | Path, calib_images: list[Path], imgsz: int,
                   per_channel: bool = True, method: str = "minmax",
                   exclude: str = "decode", percentile: float = 99.999) -> Path:
    src, dst = Path(src).resolve(), Path(dst).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        # shape inference + a couple of fusions the quantizer expects
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
        if method == "percentile":
            extra["CalibPercentile"] = percentile
        if method in ("entropy", "percentile"):
            # histogram calibrators keep everything in memory, cap the bins
            extra["CalibNumBins"] = 2048 if method == "percentile" else 128
        reader = ImageFolderReader(calib_images, imgsz)
        exclude_nodes = head_nodes(pre, exclude)
        # ORT writes calibration temp files to cwd; keep them out of the repo
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            quantize_static(
                str(pre), str(dst),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
                calibrate_method=_CALIB[method],
                nodes_to_exclude=exclude_nodes,
                extra_options=extra,
            )
        finally:
            os.chdir(cwd)
    return dst


def count_quantized(path: str | Path) -> dict:
    g = onnx.load(str(path)).graph
    ops = [n.op_type for n in g.node]
    return {
        "nodes": len(ops),
        "QuantizeLinear": ops.count("QuantizeLinear"),
        "DequantizeLinear": ops.count("DequantizeLinear"),
        "ConvInteger": ops.count("ConvInteger"),
        "Cast": ops.count("Cast"),
    }
