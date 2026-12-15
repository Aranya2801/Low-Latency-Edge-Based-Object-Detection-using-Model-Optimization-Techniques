"""Recovering a pruned model with label-free knowledge distillation.

After pruning, the student is trained to reproduce the unpruned teacher's raw head
outputs. No ground-truth boxes are used, so any folder of images works. I used the
VOC2007 trainval images, which do not overlap with VOC2007 test.

Loss, per anchor a:
  cls: BCE(student class logits, sigmoid(teacher class logits)), summed and normalised
       by the total teacher score mass (same normalisation the YOLOv8 loss uses).
  box: KL(teacher || student) over the 16 DFL bins of each box side, weighted by the
       teacher's best class score at that anchor. Background anchors carry almost no
       weight, otherwise the box term is dominated by thousands of empty locations.
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import letterbox, read_image


class UnlabeledImages(Dataset):
    def __init__(self, paths: list[Path], imgsz: int, augment: bool = True):
        self.paths = list(paths)
        self.imgsz = imgsz
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = read_image(self.paths[i])
        if self.augment:
            # random zoom-out: shrink the image before letterboxing so the student also
            # sees small objects; the teacher sees exactly the same input
            s = random.uniform(0.6, 1.0)
            if s < 0.99:
                h, w = img.shape[:2]
                img = cv2.resize(img, (max(int(w * s), 8), max(int(h * s), 8)))
        x, _ = letterbox(img, self.imgsz)
        if self.augment:
            if random.random() < 0.5:
                x = x[:, ::-1]
            if random.random() < 0.5:
                hsv = cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 1] *= random.uniform(0.7, 1.3)
                hsv[..., 2] *= random.uniform(0.7, 1.3)
                x = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(x).float().div_(255.0)


def _raw_head(out) -> tuple[torch.Tensor, torch.Tensor]:
    """(boxes (B,64,A), scores (B,nc,A)) from a DetectionModel output in either mode."""
    if isinstance(out, tuple):
        out = out[1]
    if isinstance(out, dict) and "one2many" in out:
        out = out["one2many"]
    return out["boxes"], out["scores"]


def kd_loss(s_box, s_cls, t_box, t_cls, reg_max: int = 16, box_weight: float = 1.0,
            temperature: float = 1.0):
    t_prob = t_cls.sigmoid()
    cls = F.binary_cross_entropy_with_logits(s_cls, t_prob, reduction="sum")
    cls = cls / t_prob.sum().clamp(min=1.0)

    B, _, A = s_box.shape
    sb = s_box.view(B, 4, reg_max, A)
    tb = t_box.view(B, 4, reg_max, A)
    T = temperature
    kl = F.kl_div(F.log_softmax(sb / T, 2), F.log_softmax(tb / T, 2), reduction="none",
                  log_target=True).sum(2).mean(1) * (T * T)  # (B, A)
    w = t_prob.max(1).values  # (B, A)
    box = (kl * w).sum() / w.sum().clamp(min=1e-6)
    return cls + box_weight * box, cls.detach(), box.detach()


class _HeadInputs:
    """Forward pre-hook that stores the feature maps going into the Detect head."""

    def __init__(self, model):
        self.feats = None
        self.handle = model.model[-1].register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        self.feats = list(args[0])

    def remove(self):
        self.handle.remove()


def feature_loss(s_feats, t_feats, adapters):
    """Relative MSE between adapted student features and teacher features (P3, P4, P5).

    The pruned student has fewer channels, so a 1x1 conv per level maps it back to the
    teacher's width. Dividing by the teacher's mean square keeps the three levels on a
    similar scale."""
    total = 0.0
    for s, t, a in zip(s_feats, t_feats, adapters):
        total = total + F.mse_loss(a(s), t) / (t.pow(2).mean() + 1e-6)
    return total / len(adapters)


class ModelEMA:
    def __init__(self, model, decay=0.999, tau=500):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0
        self.decay = lambda n: decay * (1 - math.exp(-n / tau))

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def distill(student, teacher, image_paths: list[Path], imgsz: int = 640, epochs: int = 1,
            batch_size: int = 8, lr: float = 1e-3, weight_decay: float = 5e-4,
            box_weight: float = 1.0, feat_weight: float = 0.0, workers: int = 1, log_every: int = 20,
            max_steps: int | None = None, seed: int = 0, log_fn=print,
            ckpt_path: str | Path | None = None, ckpt_every: int = 100):
    """Train `student` to match `teacher`. Returns the EMA copy of the student.

    With ckpt_path set, state is saved every `ckpt_every` steps and an existing
    checkpoint is resumed. My runs got interrupted more than once on a shared VM. The
    data order after a resume is not the same as in an uninterrupted run.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    teacher = teacher.float().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = student.float().train()
    for p in student.parameters():
        p.requires_grad_(True)

    # EMA copy first: deepcopy would also copy the hooks registered below
    ema = ModelEMA(student)

    # 1x1 adapters for feature distillation, sized from one dry run
    t_hook, s_hook = _HeadInputs(teacher), _HeadInputs(student)
    with torch.no_grad():
        probe = torch.zeros(1, 3, imgsz, imgsz)
        teacher(probe)
        student.eval()
        student(probe)
        student.train()
    adapters = torch.nn.ModuleList(
        torch.nn.Conv2d(s.shape[1], t.shape[1], 1) for s, t in zip(s_hook.feats, t_hook.feats))
    use_feat = feat_weight > 0

    loader = DataLoader(UnlabeledImages(image_paths, imgsz), batch_size=batch_size, shuffle=True,
                        num_workers=workers, drop_last=True, persistent_workers=workers > 0)
    steps = epochs * len(loader)
    if max_steps:
        steps = min(steps, max_steps)
    warmup = max(1, min(100, steps // 10))

    # no weight decay on BN and biases
    decay, no_decay = [], []
    for n, p in student.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if use_feat:
        groups.append({"params": list(adapters.parameters()), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=lr)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))

    step, t0 = 0, time.time()
    history = []
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        adapters.load_state_dict(ck["adapters"])
        opt.load_state_dict(ck["opt"])
        step, history = ck["step"], ck["history"]
        torch.manual_seed(seed + step)
        random.seed(seed + step)
        log_fn(f"resumed from step {step}")
    start_step = step
    while step < steps:
        for x in loader:
            if step >= steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.no_grad():
                t_box, t_cls = _raw_head(teacher(x))
            s_box, s_cls = _raw_head(student(x))
            loss, lc, lb = kd_loss(s_box, s_cls, t_box, t_cls, box_weight=box_weight)
            if use_feat:
                lf = feature_loss(s_hook.feats, t_hook.feats, adapters)
                loss = loss + feat_weight * lf
            else:
                lf = torch.zeros(())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            opt.step()
            ema.update(student)
            step += 1
            history.append((step, loss.item(), lc.item(), lb.item(), lf.item()))
            if step % log_every == 0 or step == steps:
                el = time.time() - t0
                log_fn(f"step {step}/{steps} loss {loss.item():.4f} (cls {lc:.4f} box {lb:.4f} feat {lf.item():.4f}) "
                       f"lr {lr_at(step - 1):.2e} {el / max(step - start_step, 1):.2f}s/step")
            if ckpt_path and (step % ckpt_every == 0 or step == steps):
                tmp = Path(str(ckpt_path) + ".tmp")
                torch.save({"student": student.state_dict(), "ema": ema.ema.state_dict(),
                            "ema_updates": ema.updates, "adapters": adapters.state_dict(),
                            "opt": opt.state_dict(), "step": step, "history": history}, tmp)
                tmp.replace(ckpt_path)
    t_hook.remove()
    s_hook.remove()
    return ema.ema.eval(), history
