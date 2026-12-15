"""Experiment 3: structured pruning, then recovery by label-free distillation.

For one pruning ratio this script
  1. prunes YOLOv8n with Torch-Pruning (L2 group magnitude)
  2. evaluates the pruned model as-is, and again after re-estimating BatchNorm statistics
  3. distils it from the unpruned YOLOv8n on unlabeled VOC2007 trainval images
  4. exports the recovered model to ONNX FP32 and INT8, evaluates both

The learning rate matters a lot here. With AdamW at 1e-3 the pruned model recovered
almost nothing; 3e-4 worked best in 150-step pilot runs (report, section 4.3).

    python scripts/prune_distill.py --ratio 0.25 --epochs 2
"""

import argparse
import json
import random
from pathlib import Path

import torch

from edgedet.distill import UnlabeledImages, distill
from edgedet.experiment import eval_onnx
from edgedet.export import export_onnx, load_ultralytics
from edgedet.prune import count_macs, count_params, prune_yolov8, recalibrate_bn
from edgedet.quantize import to_int8_static


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--teacher", default=None, help="defaults to --weights")
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--box-weight", type=float, default=1.0)
    ap.add_argument("--feat-weight", type=float, default=0.0,
                    help="weight of the neck feature loss; did not help in my pilots")
    ap.add_argument("--bn-images", type=int, default=256)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--quant-exclude", default="decode")
    ap.add_argument("--quant-method", default="percentile")
    ap.add_argument("--calib", type=int, default=16)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    tag = f"{Path(a.weights).stem}_p{int(round(a.ratio * 100)):02d}"
    out = Path(a.models) / "pruned"
    out.mkdir(parents=True, exist_ok=True)
    log_dir = Path("results") / "distill"
    log_dir.mkdir(parents=True, exist_ok=True)

    base = load_ultralytics(a.weights)
    teacher = load_ultralytics(a.teacher or a.weights)
    pruned = prune_yolov8(base, a.ratio, imgsz=a.imgsz)
    info = {
        "ratio": a.ratio,
        "params_base": count_params(base), "macs_base": count_macs(base, a.imgsz),
        "params_pruned": count_params(pruned), "macs_pruned": count_macs(pruned, a.imgsz),
        "epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch, "lr": a.lr,
        "feat_weight": a.feat_weight,
        "teacher": str(a.teacher or a.weights),
    }
    print(json.dumps(info, indent=2))

    # 2. no recovery
    p_onnx = out / f"{tag}_nokd_{a.imgsz}_fp32.onnx"
    export_onnx(pruned, p_onnx, a.imgsz)
    eval_onnx(p_onnx, f"pruned/{tag}_nokd_fp32", a.data)

    voc = Path(a.data) / "VOCdevkit" / "VOC2007"
    ids = (voc / "ImageSets" / "Main" / "trainval.txt").read_text().split()
    images = [voc / "JPEGImages" / f"{i}.jpg" for i in ids]

    # 2b. BatchNorm re-estimation only, no training
    ds = UnlabeledImages(sorted(random.Random(1).sample(images, a.bn_images)), a.imgsz, augment=False)
    pruned = recalibrate_bn(pruned, torch.stack([ds[i] for i in range(len(ds))]))
    bn_onnx = out / f"{tag}_bnrecal_{a.imgsz}_fp32.onnx"
    export_onnx(pruned, bn_onnx, a.imgsz)
    eval_onnx(bn_onnx, f"pruned/{tag}_bnrecal_fp32", a.data)

    # 3. distillation on VOC2007 trainval images (labels are never read)
    log_f = open(log_dir / f"{tag}.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    student, history = distill(pruned, teacher, images, imgsz=a.imgsz, epochs=a.epochs,
                               batch_size=a.batch, lr=a.lr, box_weight=a.box_weight,
                               feat_weight=a.feat_weight, log_fn=log,
                               ckpt_path=out / f"{tag}_distill_ckpt.pt")
    with open(log_dir / f"{tag}_history.csv", "w") as f:
        f.write("step,loss,cls,box,feat\n")
        for s, l, c, b, ft in history:
            f.write(f"{s},{l:.5f},{c:.5f},{b:.5f},{ft:.5f}\n")
    torch.save({"model": student.float(), "info": info}, out / f"{tag}_kd.pt")

    # 4. export + quantize the recovered model
    kd_onnx = out / f"{tag}_kd_{a.imgsz}_fp32.onnx"
    export_onnx(student, kd_onnx, a.imgsz)
    r32 = eval_onnx(kd_onnx, f"pruned/{tag}_kd_fp32", a.data)
    calib = sorted(random.Random(0).sample(images, a.calib))
    kd_int8 = out / f"{tag}_kd_{a.imgsz}_int8.onnx"
    to_int8_static(kd_onnx, kd_int8, calib, a.imgsz, method=a.quant_method,
                   exclude=a.quant_exclude)
    r8 = eval_onnx(kd_int8, f"pruned/{tag}_kd_int8", a.data)
    info.update({"kd_fp32_mAP50_95": r32["mAP50_95"], "kd_int8_mAP50_95": r8["mAP50_95"]})
    (log_dir / f"{tag}_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
