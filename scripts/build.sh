#!/usr/bin/env bash
# Downloads ONNX Runtime if needed, builds everything and runs the unit tests.
# Run from the repo root:  bash scripts/build.sh
set -euo pipefail
bash scripts/get_onnxruntime.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
