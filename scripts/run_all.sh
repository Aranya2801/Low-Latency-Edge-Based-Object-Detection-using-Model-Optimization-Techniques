#!/usr/bin/env bash
# Everything in the report, in order. About 6 hours on a 2-core VM, most of it in
# evaluation and distillation. Run the benchmark step with nothing else on the machine.
set -euo pipefail
export PYTHONPATH=.

bash scripts/download_data.sh
mkdir -p models
python -c "from edgedet.export import *; export_onnx(load_ultralytics('weights/yolov8n.pt'), 'models/yolov8n_640_fp32.onnx', 640)"
python scripts/check_evaluator.py --onnx models/yolov8n_640_fp32.onnx --coco128 data/coco128
python scripts/quant_ablation.py
python scripts/resolution_sweep.py --weights weights/yolov8n.pt --sizes 320 416 512 640
python scripts/resolution_sweep.py --weights weights/yolov8s.pt --sizes 320 416
# percentile calibration holds all activations in memory (~0.5 GB per image for v8s at 640)
python scripts/resolution_sweep.py --weights weights/yolov8s.pt --sizes 640 --calib 8
python scripts/prune_distill.py --ratio 0.25 --epochs 2

# timing: nothing else should be running from here on
python scripts/benchmark.py models/yolov8n_640_fp32.onnx models/quant models/res \
    models/pruned/yolov8n_p25_kd_640_fp32.onnx models/pruned/yolov8n_p25_kd_640_int8.onnx \
    --threads 1 2 --out results/latency.csv
python scripts/pruning_alignment.py
python scripts/make_figures.py
