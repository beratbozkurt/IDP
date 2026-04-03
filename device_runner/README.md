Validation-local Android runner bundle.

Included here:
- `run_onnx.cpp`: benchmark source used by Pixel validation
- `run_onnx_arm64`: current compiled Android binary
- `ort_android/headers`: minimal ONNX Runtime Android headers needed to rebuild
- `ort_android/jni/arm64-v8a/libonnxruntime.so`: runtime library pushed to device
- `build_android_runner.sh`: minimal rebuild script for the Android binary

This folder exists so the validation workflow can be versioned and shared from
`validation/` without depending on the broader `Ndk_test/` workspace layout.
