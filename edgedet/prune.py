"""Structured channel pruning for YOLOv8 with Torch-Pruning (DepGraph).

Two things have to be handled before the pruner sees the model:

1. C2f splits the output of cv1 with tensor.chunk(2). DepGraph can follow that in
   recent versions, but the two halves then have to be pruned identically, which wastes
   most of the freedom. Replacing cv1 with two separate convs (cv0, cv1) gives the same
   function and lets each half be pruned on its own. The idea comes from the YOLOv8
   example in the Torch-Pruning repo.
2. The last 1x1 convs of the Detect head produce the 64 DFL bins and 80 class logits.
   Those output channels have a fixed meaning, so they are excluded, as is the DFL conv.
"""

from __future__ import annotations

import copy

import torch
import torch_pruning as tp
from torch import nn
from ultralytics.nn.modules import C2f, Detect


class C2fSplit(nn.Module):
    """C2f with cv1 split into two convs. Same output as C2f for the copied weights."""

    def __init__(self, src: C2f):
        super().__init__()
        c = src.c
        self.c = c
        self.cv0 = copy.deepcopy(src.cv1)
        self.cv1 = copy.deepcopy(src.cv1)
        for dst, sl in ((self.cv0, slice(0, c)), (self.cv1, slice(c, 2 * c))):
            dst.conv.out_channels = c
            dst.conv.weight = nn.Parameter(src.cv1.conv.weight.data[sl].clone())
            if src.cv1.conv.bias is not None:
                dst.conv.bias = nn.Parameter(src.cv1.conv.bias.data[sl].clone())
            bn, sbn = dst.bn, src.cv1.bn
            bn.num_features = c
            bn.weight = nn.Parameter(sbn.weight.data[sl].clone())
            bn.bias = nn.Parameter(sbn.bias.data[sl].clone())
            bn.running_mean = sbn.running_mean.data[sl].clone()
            bn.running_var = sbn.running_var.data[sl].clone()
        self.cv2 = src.cv2
        self.m = src.m
        # bookkeeping attributes Ultralytics reads when walking the model
        for k in ("f", "i", "type", "np"):
            if hasattr(src, k):
                setattr(self, k, getattr(src, k))

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def split_c2f(model: nn.Module) -> nn.Module:
    """Replace every C2f in place. Works on a DetectionModel."""
    for name, child in list(model.named_children()):
        if type(child) is C2f:
            setattr(model, name, C2fSplit(child))
        else:
            split_c2f(child)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, imgsz: int = 640) -> int:
    was_training = model.training
    model.eval()
    macs, _ = tp.utils.count_ops_and_params(model, torch.zeros(1, 3, imgsz, imgsz))
    model.train(was_training)
    return int(macs)


def _ignored_layers(model: nn.Module, protect_stem: int = 3) -> list[nn.Module]:
    ignored = []
    # the first `protect_stem` layers (the 16- and 32-channel ones in YOLOv8n) keep their width
    for layer in list(model.model)[:protect_stem]:
        ignored += [m for m in layer.modules() if isinstance(m, nn.Conv2d)]
    for m in model.modules():
        if isinstance(m, Detect):
            for branch in list(m.cv2) + list(m.cv3):
                ignored.append(branch[-1])  # final 1x1 conv with fixed outputs
            ignored.append(m.dfl)
    return ignored


def prune_yolov8(model: nn.Module, ratio: float, imgsz: int = 640, importance: str = "l2",
                 round_to: int | None = 8, protect_stem: int = 3,
                 global_pruning: bool = False) -> nn.Module:
    """Remove `ratio` of the channels in every prunable group.

    round_to=8 keeps channel counts a multiple of 8. Without it a 10%-pruned model was no
    faster than the unpruned one on CPU, despite 20% fewer MACs (odd widths like 57 or 115
    do not fit ORT's vectorised kernels, see results/pruning_alignment.csv).

    Rounding has a catch for YOLOv8n: the first three layers only have 16 and 32 channels,
    and a 10% ratio rounded them down to 8 and 24. protect_stem leaves those layers alone.
    """
    model = copy.deepcopy(model).float()
    split_c2f(model)
    for p in model.parameters():
        p.requires_grad_(True)
    # Detect behaves differently in train/eval. Trace in train mode so the graph
    # stops at the raw head outputs and does not include the anchor decode.
    model.train()
    imp = {
        "l1": tp.importance.GroupMagnitudeImportance(p=1),
        "l2": tp.importance.GroupMagnitudeImportance(p=2),
        "bn": tp.importance.BNScaleImportance(),
        "lamp": tp.importance.LAMPImportance(p=2),
        "random": tp.importance.RandomImportance(),
    }[importance]

    def out_transform(out):
        if isinstance(out, dict):
            return out["boxes"].sum() + out["scores"].sum()
        if isinstance(out, (list, tuple)):
            return sum(o.sum() for o in out if torch.is_tensor(o))
        return out.sum()

    pruner = tp.pruner.BasePruner(
        model,
        torch.randn(1, 3, imgsz, imgsz),
        importance=imp,
        pruning_ratio=ratio,
        global_pruning=global_pruning,
        ignored_layers=_ignored_layers(model, protect_stem),
        round_to=round_to,
        output_transform=out_transform,
    )
    pruner.step()
    model.eval()
    return model


@torch.no_grad()
def recalibrate_bn(model: nn.Module, images: torch.Tensor | list, batch_size: int = 16) -> nn.Module:
    """Re-estimate BatchNorm running statistics after pruning, without training.

    Removing channels changes the input distribution of every following layer, so the
    stored BN means and variances are wrong. This resets them and runs a few hundred
    images through the model in train mode (cumulative average, momentum=None).
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        x = batch if torch.is_tensor(batch) else torch.stack(list(batch))
        model(x)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.03  # ultralytics default
    return model.eval()
