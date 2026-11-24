#!/usr/bin/env bash
# Export the AI Vision detection+segmentation model to ONNX and package it as
# the install asset. MAINTAINER TOOL — run once when the model changes, not by
# the installer. The zgx env deliberately carries no torch/ultralytics, so the
# export happens in a throwaway venv outside the repo; the device install stays
# offline and just extracts assets/yolo26s-seg-onnx.tar.gz (install.py Phase 4).
#
#   bash ~/demos/ai-vision/tools/export_model.sh
#
# Output: demos/assets/yolo26s-seg-onnx.tar.gz  (contains yolo26s-seg.onnx)
#
# Shape notes: imgsz 1088 must match INPUT_W/INPUT_H in vision_engine.py. FP32
# ONNX on purpose — build_engine.py's FP16 flag still gives FP16 compute under
# TensorRT, and ORT on CPU (AMD fallback) is faster in FP32.
set -euo pipefail

MODEL="${MODEL:-yolo26s-seg}"
IMGSZ=1088
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS="$(cd "$HERE/../.." && pwd)/assets"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/zgx-yolo-export.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "▸ venv in $WORK"
python3 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install -q --upgrade pip
# CPU torch is enough for an ONNX export.
"$PY" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision ultralytics onnx onnxslim

cd "$WORK"
echo "▸ exporting $MODEL.pt → ONNX @ ${IMGSZ}px"
"$PY" - "$MODEL" "$IMGSZ" <<'PY'
import sys
from ultralytics import YOLO
model, imgsz = sys.argv[1], int(sys.argv[2])
YOLO(f"{model}.pt").export(format="onnx", imgsz=imgsz, opset=20, simplify=True, dynamic=False)
import onnx
m = onnx.load(f"{model}.onnx")
def shp(v): return [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
for v in m.graph.input:  print("  input ", v.name, shp(v))
for v in m.graph.output: print("  output", v.name, shp(v))
PY

mkdir -p "$ASSETS"
tar czf "$ASSETS/$MODEL-onnx.tar.gz" "$MODEL.onnx"
ls -la "$ASSETS/$MODEL-onnx.tar.gz"
echo "✓ done — extract with: tar xzf $ASSETS/$MODEL-onnx.tar.gz -C \$HOME"
