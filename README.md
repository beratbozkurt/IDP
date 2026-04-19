# Energy Measurement Validation

This folder contains the reproducible validation pipeline for measuring ONNX
inference energy on a Google Pixel and, secondarily, on a MacBook.

The main setup is **Pixel + Perfetto**. It runs ONNX models on the phone, records
Perfetto power-rail traces, extracts inference-window energy, and writes CSV
outputs that can be used for repeatability analysis or estimator validation.

## What Is In This Repo?

| Path | Purpose |
|---|---|
| `validation_config.yaml` | Shared timing, device, rail, and model configuration |
| `device_runner/` | Android C++ ONNX Runtime runner and required shared libraries |
| `models/` | local ONNX model bundle used by validation, ignored by git because it is large |
| `perfetto_validation.py` | Main Pixel/Perfetto repeatability and sensitivity runner |
| `batterystats_validation.py` | Secondary Pixel battery/sysfs measurement runner |
| `codecarbon_validation.py` | MacBook CodeCarbon baseline runner |
| `analyze_validation.py` | Builds repeatability/sensitivity tables and plots |
| `perfetto_discharge_verification.py` | Runs one long Perfetto discharge verification |
| `plot_discharge_timeseries.py` | Plots discharge verification outputs |
| `tables/` | Final analysis tables |
| `plots/` | Final analysis plots |

## Android Runner Bundle

`device_runner/` is intentionally bundled so this validation folder does not
depend on the old `Ndk_test/` workspace layout.

Included:

- `run_onnx.cpp`: benchmark source used by Pixel validation
- `run_onnx_arm64`: compiled Android ARM64 benchmark binary
- `build_android_runner.sh`: rebuild helper for the benchmark binary
- `ort_android/headers`: minimal ONNX Runtime Android headers
- `ort_android/jni/arm64-v8a/libonnxruntime.so`: ONNX Runtime shared library
- `ort_android/jni/arm64-v8a/libc++_shared.so`: Android C++ runtime library

## Recommended Workflow

Use this path when you want to reproduce the final phone-side measurements.

Install Python dependencies once:

```bash
cd validation
python3 -m pip install -r requirements.txt
```

Shortcut commands are available with:

```bash
cd validation
make help
```

```bash
cd validation

# CPU repeatability with the shared final CPU timing profile.
python3 perfetto_validation.py repeatability --provider cpu --reps 10

# NNAPI repeatability.
# NNAPI final runs use a 3 s silence override.
python3 perfetto_validation.py repeatability \
  --provider nnapi \
  --reps 10 \
  --silence-s 3 \
  --output-dir perfetto_results_nnapi_final_w06_s03_m48_c00

# Analyze retained result folders.
python3 analyze_validation.py \
  --only repeat \
  --perfetto-dir perfetto_results_cpu_final_w06_s00_m48_c00 \
  --perfetto-dir perfetto_results_nnapi_final_w06_s03_m48_c00 \
  --plots-dir plots/final_perfetto_profiles_mj \
  --tables-dir tables/final_perfetto_profiles_mj
```

For long-run discharge verification:

```bash
cd validation

python3 perfetto_discharge_verification.py \
  --provider cpu \
  --workload heavy \
  --measurement-s 3600

python3 plot_discharge_timeseries.py \
  --summary-run-root perfetto_discharge_runs \
  --perfetto-in-trace-only
```

## Final Measurement Policy

The official Pixel metric is raw **mJ per inference**:

```text
mjperinf = measured inference-window energy / inference count
```

Why this metric:

- It combines runtime and power.
- It compares fast/high-power and slow/low-power runs fairly.
- It captures DVFS and thermal throttling effects better than power alone.
- Baseline-subtracted variants were tested and rejected because they increased
  variance.

## Final Timing Profile

Selected from the retained Perfetto timing sweeps:

| Provider | Warmup | Silence | Measurement | Cooldown |
|---|---:|---:|---:|---:|
| CPU | 6 s | 0 s | 48 s | 0 s |
| NNAPI | 6 s | 3 s | 48 s | 0 s |

The shared `validation_config.yaml` keeps `silence_s: 0`. For NNAPI final runs,
pass `--silence-s 3`; the override is recorded in `run_manifest.json`.

## Reproducibility Checklist

Keep these together for any reported run:

- `validation_config.yaml` or the run-specific `config_used.yaml`
- `device_runner/run_onnx_arm64`
- `device_runner/ort_android/jni/arm64-v8a/libonnxruntime.so`
- the ONNX model file from the local `models/` artifact bundle
- raw `.perfetto-trace` files
- result CSVs such as `repeatability_results.csv` or `sensitivity_results.csv`
- `run_manifest.json`

The manifest is important because it records timing values, providers, device
target, and a config snapshot for the run.

## Output Columns

Common result columns:

| Column | Meaning |
|---|---|
| `usperinf` | microseconds per inference |
| `power_w` | average selected-rail power during inference window |
| `energy_j` | total selected-rail energy during inference window |
| `mjperinf` | millijoules per inference, the primary metric |

Analysis tables use:

| Column | Meaning |
|---|---|
| `mjperinf_cv_pct` | coefficient of variation for energy per inference |
| `mjperinf_first_last_drift_pct` | first-to-last repetition drift sanity check |
| `r2_mac` | sensitivity fit quality versus MAC count |

## Artifact Policy

Keep:

- source scripts
- configs
- `device_runner/`
- final result folders with `run_manifest.json`
- final tables and plots used in reports

Keep outside git:

- `models/`, because the local model bundle is several GB
- raw trace/result archives if the repo should stay lightweight

Safe to regenerate or remove when cleaning:

- `.DS_Store`
- Python bytecode caches
- old standalone plot folders named like `plots_...`
- failed smoke-test outputs that are not referenced by a final table/report

Do not delete raw traces or model folders unless you are sure the corresponding
CSV/report no longer needs provenance.

## Current Stable Result Summary

Final implementation state:

- Primary setup: Pixel + Perfetto ODPM power rails.
- Secondary setup: Pixel + batterystats/sysfs polling.
- Baseline setup: MacBook + CodeCarbon.
- Android runner, ONNX Runtime libraries, configs, models, scripts, and result
  manifests are bundled under `validation/`.

Final Perfetto CPU repeatability, from
`perfetto_results_cpu_final_w06_s00_m48_c00`:

| Workload | mJ/inf CV |
|---|---:|
| heavy | 3.19% |
| medium | 5.25% |
| small | 7.54% |

Final Perfetto NNAPI repeatability, from
`perfetto_results_nnapi_final_w06_s03_m48_c00`:

| Workload | mJ/inf CV |
|---|---:|
| heavy | 13.89% |
| medium | 26.00% |
| small | 10.76% |

Batterystats CPU cross-check, from
`batterystats_results_cpu_final_w06_s00_m48_c00`:

| Workload | mJ/inf CV |
|---|---:|
| heavy | 15.04% |
| medium | 9.59% |
| small | 9.20% |

Discharge verification mean ratios:

| Comparison | Ratio |
|---|---:|
| selected rails / Perfetto battery discharge | 0.63x |
| all reported rails / Perfetto battery discharge | 0.79x |
| Perfetto battery / device charge counter | 0.96x |

The missing `0.21x` between all reported rails and battery discharge likely
comes from PMIC/regulator losses, background OS activity, and rails not exposed
through ODPM counters.

Estimator measurement handoff:

- dated operator sweeps
- FC asymmetrical models
- FC macruntime models
- MaxPool models
- Conv2D handoff CSVs

Conv2D status:

- CPU: 239 / 239 measured successfully.
- NNAPI: 178 / 239 measured successfully.
- 61 NNAPI failures are kept as real backend-support failures.

Remaining optional work:

- Decide whether raw trace folders should stay in git or move to external
  artifact storage.
- If a lighter public repo is needed, keep CSVs/manifests and archive raw
  traces separately.
