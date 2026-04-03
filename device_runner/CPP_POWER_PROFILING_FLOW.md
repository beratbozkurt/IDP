# C++ ONNX Runtime Power Profiling Flow

## Prerequisites
- Android NDK installed
- ONNX Runtime library for Android
- Pixel 6+ device with ODPM support
- ADB configured
- Android Studio with Profiler

---

## Step 1: Compile C++ Code for Android

```bash
cd /Users/beratbozkurt/Desktop/Semester\ 3/IDP/Ndk_test

# Set NDK path (adjust if different)
export ANDROID_NDK=/Users/beratbozkurt/Library/Android/sdk/ndk/26.1.10909125

# Compile for ARM64 (Pixel uses ARM64)
$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android21-clang++ \
  -O2 \
  -o run_onnx_arm64 \
  run_onnx.cpp \
  -I$ANDROID_NDK/sources/onnx/include \
  -Ionnxruntime-linux-aarch64-1.18.0/include \
  -Lonnxruntime-linux-aarch64-1.18.0/lib \
  -lonnxruntime \
  -lm
```

**Verify compilation:**
```bash
file run_onnx_arm64  # Should show: ELF 64-bit LSB executable, ARM aarch64
```

---

## Step 2: Push Binary and Models to Phone

```bash
# Create directory on phone
adb shell mkdir -p /data/local/tmp/onnx_benchmark/models

# Push compiled binary
adb push run_onnx_arm64 /data/local/tmp/onnx_benchmark/

# Push ONNX models
adb push ../models/zi_t/*.onnx /data/local/tmp/onnx_benchmark/models/

# Verify
adb shell ls -la /data/local/tmp/onnx_benchmark/
```

---

## Step 3: Start Perfetto Trace Recording

**In Android Studio:**
1. View → Tool Windows → Profiler
2. Click **+** → Select device and system process
3. Click **CPU** dropdown → Select **System Trace**
4. Enable **Power** in settings
5. Click **Record**

**Wait for it to start recording...**

---

## Step 4: Run Single C++ Model with Timestamps

```bash
# Record start time (epoch milliseconds)
START_TIME=$(date +%s%3N)
echo "Start time: $START_TIME"

# Run the benchmark
adb shell /data/local/tmp/onnx_benchmark/run_onnx_arm64 \
  /data/local/tmp/onnx_benchmark/models/conv_w128_h128_cin1_cout3_zi_t.onnx

# Record end time
END_TIME=$(date +%s%3N)
echo "End time: $END_TIME"
echo "Duration: $((END_TIME - START_TIME))ms"
```

**Output will show:**
```
==== ONNX MODEL BENCHMARK ====
Model: conv_w128_h128_cin1_cout3_zi_t.onnx
...
Phase 1: Warmup (6 seconds)...
Phase 2: Silent period (6 seconds)...
Phase 3: Benchmark (48 seconds)...

==== EXECUTION RESULTS ====
Benchmark inferences: XXXX
Average per inference: X.XXXXXX seconds
Throughput: XXX.X inferences/second
```

---

## Step 5: Stop Perfetto Trace and Export

1. In Android Studio Profiler, click **Stop**
2. Right-click trace → **Export trace** → Save as `cpp_trace.trace`

---

## Step 6: Export Power Data from Perfetto UI

1. Open https://ui.perfetto.dev/
2. Load `cpp_trace.trace`
3. Click **Query (SQL)**
4. Run query:
```sql
SELECT 
  ts/1000000000.0 as time_sec,
  counter_track.name as rail,
  counter.value as power_mw
FROM counter
JOIN counter_track ON counter.track_id = counter_track.id
WHERE counter_track.name LIKE 'power.rails.%'
ORDER BY ts
```
5. Click **Export** → Save as `cpp_data_export.tsv`

---

## Step 7: Create Timestamps CSV

Create `cpp_timestamps.csv` manually:
```csv
model_name,provider,start_timestamp,end_timestamp,usperinf
conv_w128_h128_cin1_cout3_zi_t.onnx,CPP,1769260545821,1769260549821,12345.67
```

**Where:**
- `start_timestamp` = START_TIME from Step 4
- `end_timestamp` = END_TIME from Step 4
- `usperinf` = Average per inference × 1,000,000 (from C++ output)

---

## Step 8: Run Power Analysis

```bash
cd /Users/beratbozkurt/Desktop/Semester\ 3/IDP/PixelOnnxBenchmark

python3 analyze_power_data.py cpp_data_export.tsv cpp_timestamps.csv
```

**Outputs:**
- `power_analysis_detailed.csv` - All power rails
- `power_analysis_summary.csv` - Key metrics
- `power_analysis_models.csv` - Per-model breakdown

---

## Step 9: Compare C++ vs ONNX/NNAPI

**Repeat Steps 3-8 for:**
- Different ONNX models
- Different operation types (conv, relu, add, mul, tconv)
- Same models with ONNX+CPU vs C++ native

**Create comparison:**
```bash
# Side-by-side comparison
paste power_analysis_summary_cpp.csv power_analysis_summary_onnx.csv > comparison.csv
```

---

## Full Batch Benchmark (All Models)

```bash
# Create a script to run all models
cat > run_all_cpp.sh << 'EOF'
#!/bin/bash
MODELS_DIR=/data/local/tmp/onnx_benchmark/models
BIN=/data/local/tmp/onnx_benchmark/run_onnx_arm64
CSV=/sdcard/cpp_timestamps.csv

# Create CSV header
adb shell "echo 'model_name,provider,start_timestamp,end_timestamp,usperinf' > $CSV"

# Run each model
for model in $MODELS_DIR/*.onnx; do
  MODEL_NAME=$(basename $model)
  echo "Running: $MODEL_NAME"
  
  START=$(date +%s%3N)
  adb shell "$BIN $model" > /tmp/$MODEL_NAME.log
  END=$(date +%s%3N)
  
  # Extract inference time from output
  USPERINF=$(grep "Average per inference" /tmp/$MODEL_NAME.log | awk '{print $4}' | sed 's/seconds//')
  USPERINF_US=$(echo "$USPERINF * 1000000" | bc -l)
  
  # Append to CSV
  adb shell "echo '$MODEL_NAME,CPP,$START,$END,$USPERINF_US' >> $CSV"
  
  # Wait between models
  sleep 10
done

# Pull results
adb pull $CSV ./cpp_timestamps.csv
EOF

chmod +x run_all_cpp.sh
./run_all_cpp.sh
```

---

## Comparison Matrix

| Aspect | C++ Native | ONNX+CPU | ONNX+NNAPI |
|--------|-----------|----------|-----------|
| Power consumption | ? | ~157W | ~157W |
| Latency per inference | ? | ? | ~variable |
| Pixel features used | Hardware accelerators | None | NPU/TPU |
| Energy efficiency | ? | Baseline | ? |
| Implementation complexity | High | High | High |

---

## Troubleshooting

**Binary won't run:**
```bash
adb shell /data/local/tmp/onnx_benchmark/run_onnx_arm64 model.onnx
# Check if it's ARM64
file /data/local/tmp/onnx_benchmark/run_onnx_arm64
```

**Library linking issues:**
```bash
adb push onnxruntime-linux-aarch64-1.18.0/lib/libonnxruntime.so /data/local/tmp/
# Then set LD_LIBRARY_PATH
adb shell "LD_LIBRARY_PATH=/data/local/tmp:$LD_LIBRARY_PATH /data/local/tmp/onnx_benchmark/run_onnx_arm64 model.onnx"
```

**Timestamp mismatch in analysis:**
- Ensure phone time syncs with desktop: `adb shell date`
- Perfetto may have different timezone - look for time_offset in script output

---

## Next Steps

1. Run single C++ model to verify profiling works
2. Compare power/latency vs ONNX benchmarks
3. Analyze which Pixel features C++ can access
4. Determine if custom C++ implementation is worth the effort
