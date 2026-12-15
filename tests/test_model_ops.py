"""Tests that need torch/ultralytics but no downloaded weights (models are built from
the yaml config with random init)."""

import numpy as np
import pytest
import torch

ultralytics = pytest.importorskip("ultralytics")
from ultralytics.nn.modules import C2f  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

from edgedet.export import export_onnx  # noqa: E402
from edgedet.prune import C2fSplit, count_params, prune_yolov8  # noqa: E402
from edgedet.quantize import head_nodes  # noqa: E402
from edgedet.runtime import OrtModel  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    m = DetectionModel("yolov8n.yaml", nc=80, verbose=False)
    return m.eval()


def test_c2f_split_is_exact():
    torch.manual_seed(0)
    block = C2f(32, 64, n=2, shortcut=True).eval()
    # give BN non-trivial stats so the copy has something to get wrong
    for m in block.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-1, 1)
            m.running_var.uniform_(0.5, 2)
    split = C2fSplit(block).eval()
    x = torch.randn(2, 32, 20, 20)
    with torch.no_grad():
        assert torch.allclose(block(x), split(x), atol=1e-6)


def test_pruning_shrinks_and_still_runs(tiny_model):
    pruned = prune_yolov8(tiny_model, 0.5, imgsz=160)
    assert count_params(pruned) < 0.4 * count_params(tiny_model)
    with torch.no_grad():
        y = pruned(torch.zeros(1, 3, 160, 160))[0]
    assert y.shape == (1, 84, 20 * 20 + 10 * 10 + 5 * 5)  # strides 8, 16, 32 at 160 px


def test_export_matches_torch(tiny_model, tmp_path):
    p = export_onnx(tiny_model, tmp_path / "m.onnx", imgsz=160)
    x = np.random.rand(1, 3, 160, 160).astype(np.float32)
    with torch.no_grad():
        ref = tiny_model(torch.from_numpy(x))[0].numpy()
    np.testing.assert_allclose(OrtModel(p)(x), ref, rtol=1e-3, atol=1e-3)


def test_head_exclusion_levels_are_nested(tiny_model, tmp_path):
    p = export_onnx(tiny_model, tmp_path / "m.onnx", imgsz=160)
    levels = ["concat", "boxmath", "dfl", "decode", "head"]
    sets = [set(head_nodes(p, lv)) for lv in levels]
    assert head_nodes(p, "none") == []
    assert len(sets[0]) == 1
    for small, big in zip(sets, sets[1:]):
        assert small < big
