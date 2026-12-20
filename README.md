# Low-latency edge object detection with model optimization

How much faster can YOLOv8 run on a CPU, and what does each optimization cost in accuracy?
This repo answers that with measurements: INT8/FP16 quantization in ONNX Runtime,
structured pruning with distillation, and input resolution, all evaluated on the full
Pascal VOC2007 test set (4952 images) and timed on the same machine.

The full write-up, including the experiments that did not work, is in
[report/REPORT.md](report/REPORT.md).

**Live demo:** [aranya2801.github.io/Low-Latency-Edge-Based-Object-Detection-using-Model-Optimization-Techniques](https://aranya2801.github.io/Low-Latency-Edge-Based-Object-Detection-using-Model-Optimization-Techniques/)
runs the YOLOv8n 416 px INT8 model from the table below in your browser with ONNX Runtime
Web. You can switch to FP32 and benchmark both on your own device. It runs on WebAssembly,
so its timings are not comparable with the native numbers here.

## Main results

Latency is the median of 300 runs at batch size 1 with 1 and 2 threads on a 2-core
Xeon VM with AVX-512 VNNI and AMX (ONNX Runtime 1.29, CPU provider). mAP is on VOC2007 test using
the pretrained COCO weights, with no training on VOC.

| Model | Input | Precision | mAP50 | mAP50-95 | 1 thread (ms) | 2 threads (ms) | Size (MB) |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 640 | FP32 | 0.818 | 0.604 | 99.0 | 61.3 | 12.3 |
| YOLOv8n | 640 | INT8 | 0.815 | 0.600 | 49.9 | 35.9 | 3.5 |
| YOLOv8n | 512 | INT8 | 0.815 | 0.610 | 32.3 | 24.1 | 3.5 |
| YOLOv8n | 416 | INT8 | 0.797 | 0.591 | 20.8 | 16.7 | 3.4 |
| YOLOv8n | 320 | INT8 | 0.757 | 0.555 | 12.7 | 10.4 | 3.4 |
| YOLOv8s | 640 | FP32 | 0.867 | 0.669 | 277.9 | 160.8 | 42.8 |
| YOLOv8s | 416 | INT8 | 0.860 | 0.668 | 43.9 | 28.8 | 11.2 |
| YOLOv8s | 320 | INT8 | 0.838 | 0.641 | 26.6 | 19.6 | 11.1 |
| YOLOv8n, 25% pruned + KD | 640 | INT8 | 0.445 | 0.259 | 44.3 | 36.1 | 2.2 |

All 35 evaluated variants are in [results/summary.csv](results/summary.csv).

![latency vs accuracy](figures/pareto_latency_vs_map.png)

What I took away from it:

1. YOLOv8s at 320 px in INT8 beats YOLOv8n at 640 px in FP32 on both axes: 3.7x lower
   latency and +3.7 points mAP50-95. Shrinking the input of a bigger model was a better deal
   than any optimization of the small one.
2. Static INT8 is close to free if the head is handled. Quantizing the whole graph gives
   mAP 0.000, because the last Concat mixes box coordinates (0 to 640) and class scores
   (0 to 1) under one 8-bit scale and every score rounds to zero. Keeping the decode step in
   float costs about 7 ms and leaves the model within 0.4 points of FP32.
3. FP16 does nothing for speed on this CPU (97 ms vs 99 ms). It only halves the file.
   Dynamic INT8 is slower than FP32 (136 ms) and less accurate.
4. The calibration method barely mattered. Across MinMax, Entropy and
   Percentile with 8 to 512 images, mAP50-95 moved within a 0.7-point band, and using
   more MinMax images did not help.
5. Pruning YOLOv8n was not worth it here. After pruning 25% of channels the model
   scores 0 until it is retrained, and two epochs of distillation on CPU brought it back to
   only 0.26 mAP50-95 while running just 11% faster in INT8 than the unpruned model.
   Pruning also saves less time than the MAC count suggests: a 50%-pruned model has a quarter of the
   MACs but is only 30% faster in INT8, and a 10%-pruned model with unaligned channel
   widths was no faster than the original.

## Reproducing

```bash
pip install -r requirements.txt
bash scripts/download_data.sh          # VOC2007, COCO128 and YOLOv8 weights (~900 MB)
export PYTHONPATH=.

python -c "from edgedet.export import *; export_onnx(load_ultralytics('weights/yolov8n.pt'), 'models/yolov8n_640_fp32.onnx', 640)"
python scripts/check_evaluator.py --onnx models/yolov8n_640_fp32.onnx --coco128 data/coco128
python scripts/quant_ablation.py                          # experiment 1
python scripts/resolution_sweep.py                        # experiment 2
python scripts/prune_distill.py --ratio 0.25 --epochs 2   # experiment 3
python scripts/benchmark.py models --threads 1 2          # on an idle machine
python scripts/pruning_alignment.py
python scripts/make_figures.py
```

`scripts/run_all.sh` does the same in one go, with the exact arguments I used. On my 2-core
VM it takes about 6 hours, mostly evaluation and distillation.

Tests (no downloads needed): `pytest`

## Layout

```
edgedet/
  data.py         VOC loading, letterbox, COCO -> VOC class mapping
  postprocess.py  decode + class-aware NMS in numpy
  metrics.py      COCO-style mAP with VOC "difficult" handling
  export.py       PyTorch -> ONNX
  quantize.py     FP16, dynamic and static INT8, head exclusion levels
  prune.py        Torch-Pruning setup for YOLOv8, BatchNorm re-estimation
  distill.py      label-free distillation (resumable)
  bench.py        latency measurement
scripts/          one script per experiment, plus figures
results/          every number in the report, as JSON / CSV
report/REPORT.md  the write-up
docs/             the browser demo (one HTML page, two ONNX models, sample images)
```

Model files are not committed; the scripts rebuild them. The exception is the two demo
models in `docs/models/` (16 MB together), which `scripts/export_demo.py` rebuilds.

## Caveats

- One machine, a cloud Xeon with VNNI and AMX. INT8 speedups on an ARM board without
  dot-product instructions will be smaller, and absolute numbers will differ everywhere.
- VOC is easier than COCO, so the absolute mAP values are high. Compare variants against
  each other, not against published COCO numbers.
- The pruning result reflects a small CPU training budget (2 epochs, 5k unlabeled images).
  With a GPU and real labels the conclusion could change.

## License

MIT
