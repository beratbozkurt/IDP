#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="$SCRIPT_DIR/run_onnx_arm64"
COMPILER="$(command -v aarch64-linux-android31-clang++ 2>/dev/null || true)"

if [ -z "$COMPILER" ]; then
  echo "Android NDK compiler not found: aarch64-linux-android31-clang++" >&2
  exit 1
fi

"$COMPILER" \
  -static-libstdc++ \
  -fPIC \
  -I "$SCRIPT_DIR/ort_android/headers" \
  "$SCRIPT_DIR/run_onnx.cpp" \
  -L "$SCRIPT_DIR/ort_android/jni/arm64-v8a" \
  -lonnxruntime \
  -o "$OUTPUT"

echo "Built: $OUTPUT"
