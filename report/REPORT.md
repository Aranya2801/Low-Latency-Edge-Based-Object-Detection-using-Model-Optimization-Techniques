# Low-latency object detection on CPU: what quantization, pruning and input size actually buy you

Aranya Ghosh, December 2026

## 1. Question

How fast can a small detector run on a CPU before its accuracy falls apart, and which
optimisation is responsible for how much of the speedup? I took YOLOv8n (and YOLOv8s as a
size reference) and applied the usual edge-deployment tricks one at a time and in
combination:

- FP16 and INT8 conversion with ONNX Runtime (dynamic and static, several calibration methods)
- structured channel pruning, recovered with label-free knowledge distillation
- smaller input resolutions

Every number in this report was measured in this repository, on the hardware listed in
section 2.4, and can be reproduced with `scripts/run_all.sh`. The previous version of this
repo had a results table without the code to produce it. I removed it; nothing here is
copied from papers or vendor benchmarks.

## 2. Setup

### 2.1 Models

Pretrained COCO checkpoints from Ultralytics: YOLOv8n (3.16M parameters, 4.4 GMACs at
640x640) and YOLOv8s (11.2M, 14.4 GMACs). Nothing was trained on the evaluation data.

### 2.2 Evaluation data

Pascal VOC2007 test, all 4952 images. All 20 VOC classes exist in COCO
(aeroplane -> airplane, sofa -> couch, tvmonitor -> tv, and so on), so a COCO model can be
scored on VOC with a fixed class mapping and no fine-tuning. Predictions for the 60 COCO
classes that VOC does not have are dropped before NMS.

I chose VOC over COCO val2017 for a practical reason: the COCO image server was not
reachable from my machine, while VOC is mirrored on GitHub. It also gives a held-out
dataset for the distillation experiments. VOC2007 trainval (5011 images, no overlap with
test) supplies the calibration images for INT8 and the unlabeled images for distillation.

Absolute mAP on VOC is higher than the COCO numbers people usually quote for YOLOv8n
(20 easy-ish classes instead of 80). Only the differences between variants matter here.

### 2.3 Metric

mAP@0.5 and mAP@0.5:0.95 with COCO-style 101-point interpolation. VOC "difficult" objects
are ignored the way COCO ignores crowd boxes: a detection on one is neither a TP nor an FP.
Post-processing is identical for every variant (confidence 0.001, class-aware NMS at IoU 0.7,
at most 300 detections, all in numpy outside the ONNX graph).

I wrote the evaluator myself (`edgedet/metrics.py`) and checked it against pycocotools on
COCO128 with identical predictions. The two agree to floating point precision
(`results/evaluator_check.json`).

### 2.4 Hardware and latency protocol

- Intel Xeon cloud VM at 2.1 GHz, 2 logical cores. It reports AVX-512, AVX-512 VNNI,
  AVX512-FP16 and AMX-INT8, so Sapphire Rapids or newer; the exact model is hidden by the VM
- ONNX Runtime CPU execution provider, batch size 1, static input shape
- 1 and 2 intra-op threads, 30 warm-up runs, 300 timed runs, median reported
- nothing else running during the benchmark

This is a server core, not a Raspberry Pi or a Jetson. INT8 gains depend heavily on VNNI/AMX
support; on an ARM board without dot-product instructions the ratios will be different.
The absolute milliseconds will be different everywhere.

## 3. Methods

### 3.1 Export

PyTorch to ONNX (opset 17) with the TorchScript exporter, BatchNorm folded into the convs,
then cleaned with onnxslim. The graph includes the YOLOv8 box decode (DFL, anchors,
strides) and outputs a (1, 84, 8400) tensor at 640x640. NMS is not in the graph. My export
matches the PyTorch model to 2e-3 px on boxes and 1e-6 on scores.

### 3.2 Quantization

- FP16: `onnxconverter-common`, inputs and outputs kept in FP32.
- Dynamic INT8: `quantize_dynamic`, weights in INT8, activations quantized at run time.
- Static INT8: `quantize_static` in QDQ format, uint8 activations and int8 weights, which
  is the combination ORT's x86 kernels are tuned for. Calibration images are random
  VOC2007 trainval images. I varied per-tensor vs per-channel weight scales, the
  calibration method (MinMax, Entropy, Percentile), the number of calibration images,
  and how much of the detection head stays in floating point.

The last of these turned out to matter most, so here is what the head does. After the
three conv branches, the Detect module runs a softmax over 16 bins per box side (DFL),
turns the result into box corners using the anchor grid and stride, applies a sigmoid to
the class logits, and concatenates boxes and scores into one tensor. I defined five
levels of keeping this part in float (`edgedet/quantize.py: head_nodes`):

| level | kept in float |
|---|---|
| none | nothing |
| concat | only the final Concat of boxes and scores |
| boxmath | anchor and stride arithmetic after the DFL, plus the final Concat |
| dfl | the above plus the DFL softmax and its 1x1 conv |
| decode | everything after the conv branches (also the sigmoid and the reshapes) |
| head | the whole Detect module, conv branches included |

### 3.3 Pruning

Structured channel pruning with Torch-Pruning (DepGraph), L2 group magnitude importance,
the same ratio in every layer. Two details mattered:

- C2f blocks split one conv output in half with `chunk`. I replace that conv with two
  convs (`C2fSplit`), which gives exactly the same function (tested) and lets each half be
  pruned on its own.
- The final 1x1 convs of the head (64 box bins, 80 class logits) and the DFL conv have
  fixed output meanings and are never pruned. Neither are the first three layers, for
  the reason given in section 4.3.

Channel counts are rounded to multiples of 8.

### 3.4 Recovery by distillation

The pruned student is trained to reproduce the unpruned teacher's raw head outputs on
unlabeled VOC2007 trainval images. No boxes or labels are used. Loss per anchor:

- classes: BCE between student logits and the teacher's sigmoid scores, normalised by the
  teacher's total score mass (the same normalisation the YOLOv8 training loss uses)
- boxes: KL divergence between teacher and student DFL distributions for each box side,
  weighted by the teacher's best class score at that anchor, so empty background anchors
  contribute almost nothing

AdamW, lr 3e-4 with 100 warm-up steps and cosine decay, weight decay 5e-4, batch 8 at
640x640, 2 epochs (1252 steps), EMA of the weights (decay 0.999). Augmentation is a random
zoom-out, horizontal flip and an HSV jitter. Teacher and student always see the same input.
Before training, BatchNorm statistics are re-estimated on 256 images.

## 4. Results

Latencies below are the 1-thread medians from `results/latency.csv` unless marked
otherwise. Some models were benchmarked twice under different names (the FP32 640 model
is both `models/yolov8n_640_fp32.onnx` and `models/res/yolov8n_640_fp32.onnx`). Those pairs
came out at 99.0 / 101.0 ms with 1 thread and 61.3 / 71.3 ms with 2 threads, which gives
an idea of the noise on this VM: a few percent with 1 thread, up to 15% with 2. I treat
differences smaller than that as no difference.

### 4.1 Quantization (YOLOv8n, 640x640)

| Variant | Calib. images | mAP50 | mAP50-95 | ms | Size (MB) |
|---|---|---|---|---|---|
| FP32 | | 0.818 | 0.604 | 99.0 | 12.3 |
| FP16 | | 0.818 | 0.604 | 97.0 | 6.1 |
| INT8 dynamic | | 0.806 | 0.589 | 135.7 | 3.4 |
| INT8 static, per-tensor, keep decode | 128 | 0.801 | 0.581 | 50.5 | 3.5 |
| INT8 static, per-channel, keep none | 128 | 0.000 | 0.000 | 43.4 | 3.5 |
| INT8 static, per-channel, keep concat | 128 | 0.789 | 0.524 | 42.8 | 3.5 |
| INT8 static, per-channel, keep boxmath | 128 | 0.808 | 0.575 | 43.9 | 3.5 |
| INT8 static, per-channel, keep dfl | 128 | 0.810 | 0.592 | 50.0 | 3.5 |
| INT8 static, per-channel, keep decode | 128 | 0.811 | 0.593 | 51.2 | 3.5 |
| INT8 static, per-channel, keep head | 128 | 0.811 | 0.595 | 70.5 | 6.0 |

![quantization ablation](../figures/quant_ablation.png)

The head is the whole story. With everything quantized, mAP is exactly zero. The final
Concat holds box coordinates up to ~640 and class scores in [0, 1]. One uint8 scale for
that tensor gives a step of about 2.5, so every class score is rounded to 0 and nothing
passes the 0.001 confidence threshold. Keeping only that Concat in float brings back
detections (0.524), but the box coordinates are still quantized to 2.5 px steps upstream,
which hurts mAP at the strict IoU thresholds much more than at 0.5 (mAP50 0.789). Keeping
the box arithmetic in float as well fixes most of that (0.575), and keeping the DFL softmax
in float closes the rest of the gap (0.592). Going further than "decode" buys nothing:
quantizing the head's conv branches costs 0.1 points and saves 19 ms.

The DFL softmax is worth a closer look. In float it costs about 6 ms out of 50, because it
runs over 4 x 16 x 8400 values for every image. "boxmath" is the fastest setting that still
gives usable boxes (43.9 ms, -2.9 points). If I were to push this further, I would take the
DFL out of the graph and compute it in numpy only for the few hundred anchors that pass the
score threshold.

Per-channel weight scales are worth 1.2 points over per-tensor (0.593 vs 0.581) at no
cost in speed.

FP16 is a size optimisation on this CPU. ORT's CPU provider has no fast FP16
convolution path here, so the graph runs at FP32 speed (97 ms vs 99 ms). On a GPU or an
ARM core with FP16 arithmetic this would look different.

Dynamic quantization is slower than FP32. ORT runs dynamically quantized convs as
ConvInteger, which spends its time quantizing activations on the fly.

Calibration method and size (all per-channel, decode kept in float):

| Method | Images | mAP50-95 |
|---|---|---|
| MinMax | 8 | 0.5957 |
| MinMax | 16 | 0.5979 |
| MinMax | 32 | 0.5958 |
| MinMax | 128 | 0.5935 |
| MinMax | 512 | 0.5948 |
| Entropy | 16 | 0.5979 |
| Percentile 99.99 | 16 | 0.5983 |
| Percentile 99.999 | 16 | 0.6002 |

The spread is 0.7 points end to end. More MinMax images did not help; a larger set is
more likely to contain one image with an extreme activation, which widens the range for
everyone. Percentile at 99.999 was the best setting and is what the later experiments
use. The histogram calibrators (Entropy, Percentile) keep every activation of every
calibration image in memory, about 260 MB per image for YOLOv8n at 640. That is why they
were run with 16 images, and why YOLOv8s at 640 had to be calibrated with 8.

Per class, INT8 (percentile, decode in float) moves AP50 by between -1.5 and +0.4 points.
Sofa and bird lose the most:

![per class](../figures/per_class_ap_change.png)

### 4.2 Input resolution and model size

| Model | Input | FP32 mAP50-95 | INT8 mAP50-95 | FP32 ms | INT8 ms | INT8 ms, 2 threads |
|---|---|---|---|---|---|---|
| YOLOv8n | 320 | 0.563 | 0.555 | 25.3 | 12.7 | 10.4 |
| YOLOv8n | 416 | 0.598 | 0.591 | 40.5 | 20.8 | 16.7 |
| YOLOv8n | 512 | 0.614 | 0.610 | 65.6 | 32.3 | 24.1 |
| YOLOv8n | 640 | 0.604 | 0.600 | 101.0 | 51.2 | 36.2 |
| YOLOv8s | 320 | 0.642 | 0.641 | 66.2 | 26.6 | 19.6 |
| YOLOv8s | 416 | 0.670 | 0.668 | 111.2 | 43.9 | 28.8 |
| YOLOv8s | 640 | 0.669 | 0.664 | 277.9 | 116.3 | 82.0 |

![pareto](../figures/pareto_latency_vs_map.png)

Three things stand out.

First, YOLOv8s at 320 in INT8 (26.6 ms, 0.641) beats YOLOv8n at 640 in FP32 (99.0 ms,
0.604) on both axes, and also beats YOLOv8n at 640 in INT8 (51.2 ms, 0.600). For any latency
budget above roughly 25 ms on this CPU, the small model is never the right choice. The
INT8 YOLOv8s curve sits on the frontier from 26 ms up.

Second, 640 is not the best input size for VOC. YOLOv8n is more accurate at 512 than at
640, and YOLOv8s is as accurate at 416 as at 640. VOC objects are large relative to the
image (VOC images are around 500x375, so 640 is an upscale), and the COCO-trained models
seem to be past their best scale there. On a dataset with small objects, such as drone
footage, this would almost certainly reverse.

Third, INT8 costs YOLOv8s almost nothing (0.1 to 0.5 points) and gives it a bigger speedup
(2.4 to 2.5x) than YOLOv8n gets (2.0x). The larger convs have more arithmetic per memory
access, which is where VNNI/AMX help.

### 4.3 Pruning and distillation (YOLOv8n, 640x640, 25% of channels)

| Step | mAP50 | mAP50-95 | FP32 ms | INT8 ms |
|---|---|---|---|---|
| unpruned | 0.818 | 0.604 | 99.0 | 49.9 |
| pruned, nothing else | 0.000 | 0.000 | | |
| + BatchNorm re-estimated (256 images) | 0.007 | 0.002 | | |
| + distillation, 2 epochs | 0.452 | 0.261 | 77.3 | 44.3 |

Params 3.16M to 1.77M, MACs 4.40G to 2.62G. The early layers are kept at full width
(see below), which is why MACs drop less than parameters.

This is the experiment that did not work out, and getting to these numbers took several
attempts.

The first runs used AdamW at lr 1e-3 and recovered almost nothing (0.09 mAP50-95 after
2 epochs). Short 150-step pilot runs, scored on 150 test images, showed the learning rate
was the problem:

| lr | feature loss | mAP50-95 after 150 steps |
|---|---|---|
| 1e-3 | no | 0.018 |
| 1e-3 | yes | 0.019 |
| 3e-4 | yes | 0.081 |
| 3e-4 | no | 0.091 |
| 1e-4 | yes | 0.065 |

I also tried distilling the three neck feature maps through 1x1 adapters, on the idea that
denser supervision would speed up recovery. It made no difference at this budget, so the
final runs leave it off (`--feat-weight` turns it back on).

Even with the better learning rate, the pruned model ends at 0.26 mAP50-95. The loss curve
is still going down slowly at the end, so more epochs would help, but at 50 minutes per
epoch on two CPU cores I stopped there.

![distillation loss](../figures/distillation_loss.png)

Two more findings came out of the pruning work.

Which channels you remove barely matters; retraining does. At 10% pruning followed
by BatchNorm re-estimation, L2 magnitude, LAMP, BN-scale and random selection all landed
between 0.09 and 0.12 mAP50-95 (100 test images). This matches Liu et al., "Rethinking the
Value of Network Pruning" (ICLR 2019).

Channel widths matter on CPU. Timing with interleaved rounds
(`results/pruning_alignment.csv`, median of 3 rounds, 1 thread):

| Pruned | Rounded to 8 | Stem kept | Params (M) | GMACs | FP32 ms | INT8 ms |
|---|---|---|---|---|---|---|
| 0% | | | 3.16 | 4.40 | 106.1 | 55.7 |
| 10% | no | no | 2.54 | 3.51 | 120.4 | 56.2 |
| 10% | yes | no | 2.42 | 3.16 | 93.1 | 47.3 |
| 10% | yes | yes | 2.43 | 3.42 | 96.2 | 50.7 |
| 25% | no | no | 1.78 | 2.51 | 75.8 | 48.2 |
| 25% | yes | no | 1.76 | 2.37 | 74.8 | 48.5 |
| 25% | yes | yes | 1.77 | 2.62 | 74.5 | 48.1 |
| 50% | no | no | 0.80 | 1.14 | 46.0 | 38.9 |
| 50% | yes | yes | 0.81 | 1.42 | 48.6 | 41.0 |

The 10% model with odd channel counts (57, 115, ...) is no faster than the original, even
with 20% fewer MACs. Rounding to multiples of 8 fixes that. But rounding has a side effect
in YOLOv8n: its first three layers have only 16 and 32 channels, and "10%" of 16 rounded to
a multiple of 8 removes half of them. My first pruning runs had this problem and also the
learning rate that was too high, so I cannot say how much each one hurt. The final runs
keep those layers at full width to be safe.

The bigger point is in the INT8 column. Halving every layer's width cuts MACs by 4x but
INT8 latency only by 30%. Once the convs are in INT8, a large share of the time goes to
things pruning does not shrink: the float decode at the end, quantize/dequantize nodes,
and memory traffic for the 8400-anchor output.

## 5. What I would recommend

For this kind of CPU, in this order:

1. Pick the input size for your data first. On VOC, 416 to 512 was as good as or better
   than 640.
2. Quantize to INT8 statically, per-channel, with the decode part of the head left in
   float. Use 16 or so calibration images; more did not help.
3. Then compare model sizes at equal latency. A quantized YOLOv8s at a smaller input beat
   every YOLOv8n configuration above 25 ms.
4. Prune only if there is a real training budget for recovery, and keep channel counts
   aligned.

## 6. Limitations

- One CPU. The 2-core VM has noisy neighbours; I report medians and repeated some
  measurements, but differences of a few percent are not meaningful.
- No ARM board or Jetson results. I did not have access to one for this project. The INT8
  gains here depend on AVX-512 VNNI and AMX.
- VOC2007 as the test set, with COCO-pretrained models and a class mapping. Absolute mAP is
  not comparable to COCO numbers.
- Pruning recovery used 2 epochs on 5011 unlabeled images. A proper fine-tune with labels
  on COCO would likely recover far more, and the conclusion about pruning could change.
- Only YOLOv8. The head problem in INT8 applies to any detector that concatenates boxes
  and scores in one output tensor, but I have not tested others.

## 7. Reproducing

`scripts/run_all.sh` runs everything. Expected time on a 2-core machine: about 2 hours for
the quantization ablation, 1.5 hours for the resolution sweep, 1 hour per pruning run, and
40 minutes for the benchmarks. Every number above is in `results/`, either in
`results/eval/*.json` (accuracy), `results/latency.csv`, `results/pruning_alignment.csv`
or `results/distill/`. `results/summary.csv` joins accuracy and latency per model.

The YOLOv8n 640 INT8 model appears twice in the results: as
`quant/yolov8n_640_int8_channel_pct99999_decode` and `res/yolov8n_640_int8`. It is the same
file (same export, same 16 calibration images), benchmarked twice.
