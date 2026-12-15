#!/usr/bin/env bash
# Pascal VOC2007, COCO128 and the YOLOv8 weights. All of these are mirrored on the
# Ultralytics GitHub releases page, which was the only source reachable from my machine.
set -euo pipefail
mkdir -p data weights
R=https://github.com/ultralytics/assets/releases/download

for w in yolov8n yolov8s; do
  [ -f weights/$w.pt ] || curl -L -o weights/$w.pt $R/v8.3.0/$w.pt
done

cd data
for f in VOCtest_06-Nov-2007 VOCtrainval_06-Nov-2007; do
  if [ ! -f $f.zip ]; then curl -L -o $f.zip $R/v0.0.0/$f.zip; fi
  unzip -qn $f.zip
done
[ -d coco128 ] || { curl -L -o coco128.zip $R/v0.0.0/coco128.zip && unzip -qn coco128.zip; }
