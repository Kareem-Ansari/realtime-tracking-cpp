#!/usr/bin/env bash
# Runs the benchmark matrix on one video and adds the rows to results/bench.csv.
# For each model (FP32, INT8): the three-thread pipeline and the one-loop
# baseline at full speed, then the pipeline with the video played at its own
# frame rate, which behaves like a camera and shows dropped frames and latency.
# Run from the repo root:  bash scripts/bench.sh videos/walk.mp4 "Raspberry Pi 5"
set -euo pipefail
VIDEO="${1:?Usage: bash scripts/bench.sh <video> \"<device name>\"}"
DEVICE="${2:?Usage: bash scripts/bench.sh <video> \"<device name>\"}"
mkdir -p results
for MODEL in models/yolo11n_fp32.onnx models/yolo11n_int8.onnx; do
  for EXTRA in "--mode pipeline" "--mode sequential" "--mode pipeline --pace"; do
    echo "=== $MODEL $EXTRA"
    ./build/rt_track --source "$VIDEO" --model "$MODEL" --classes 0 --device "$DEVICE" --csv results/bench.csv $EXTRA
    echo
  done
done
