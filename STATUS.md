# Validation Status

This note captures where the validation work currently stands and what still
needs tightening for the task list.

## 1. Setup status

### CodeCarbon

- Implemented in `codecarbon_validation.py`.
- Uses the shared `validation_config.yaml`.
- Supports `cpu` and `coreml`.
- Reproducibility improved: future runs now emit `codecarbon_results/run_manifest.json`.

### Pixel + batterystats

- Implemented in `batterystats_validation.py`.
- Measures battery sysfs voltage/current integration and stores raw polling CSVs
  plus raw `dumpsys batterystats` dumps.
- Reproducibility improved: future runs now emit
  `batterystats_results/run_manifest.json`.

### Pixel + Perfetto

- Implemented in `perfetto_validation.py`.
- Uses `CLOCK_BOOTTIME` timestamps from the C++ benchmark to align the exact
  measurement window against Perfetto traces.
- Stores raw `.perfetto-trace` files in `perfetto_results/`.
- Reproducibility improved: future runs now emit `perfetto_results/run_manifest.json`
  with config snapshot, providers, selected device, and trace-processor availability.

Perfetto is the strongest setup in terms of measurement isolation, but the repo
still benefits from one final habit: every new run should be kept together with
its output CSV, raw traces, and manifest rather than relying on plot-folder
names alone.

## 2. Repeatability / cooldown status

Current shared config:

- `warmup_s: 10`
- `silence_s: 0`
- `measurement_s: 12`
- `cooldown_s: 0`
- `repeatability: 10`

Cooldown is now no longer an open design item for the practical default. A
reduced Perfetto sweep was run at:

- `measurement_s = 12`
- `cooldown_s = 0` and `10`
- provider `cpu`
- workload `heavy`
- `5` repetitions each

Result summary from
`validation/sweep_runs/perfetto_20260402_142608/sweep_summary.csv`:

- `0 s cooldown`: `mjperinf CV = 13.45%`
- `10 s cooldown`: `mjperinf CV = 13.11%`

Interpretation:

- the difference is negligible for the primary metric
- `10 s` did not provide a meaningful repeatability win
- keeping `0 s` avoids unnecessary waiting between repetitions

Decision:

- use `cooldown_s: 0` as the default for future runs
- if a final report later needs a more conservative rerun, `10 s` remains easy
  to test again

Ready command:

```bash
cd validation/
python run_perfetto_sweeps.py cooldown
```

## 3. Measurement duration status

Current default remains `measurement_s: 12`.

This is now supported by a reduced Perfetto duration sweep at:

- `measurement_s = 8` and `12`
- `cooldown_s = 10`
- providers `cpu` and `nnapi`
- workloads `medium` and `heavy`
- `5` repetitions each

Result summary from
`validation/sweep_runs/perfetto_20260402_142608/sweep_summary.csv`:

- CPU heavy: `8 s -> 18.02%`, `12 s -> 10.56%`
- CPU medium: `8 s -> 11.67%`, `12 s -> 10.56%`
- NNAPI heavy: `8 s -> 15.00%`, `12 s -> 5.30%`
- NNAPI medium: `8 s -> 12.37%`, `12 s -> 20.46%`

Interpretation:

- `12 s` is clearly better for heavy workloads, especially NNAPI heavy
- `12 s` is slightly better for CPU medium
- `8 s` looked better only for NNAPI medium in this reduced sweep
- overall, `12 s` is the safer single default across providers and workload
  sizes

Decision:

- keep `measurement_s: 12` as the default
- treat `8 s` as a fast exploratory option, not the main default
- if you need the most defensible cross-provider setup, stick to `12 s`

## 3b. Full timing combination search

If the real goal is to choose the best full tuple
`(warmup_s, silence_s, measurement_s, cooldown_s)`, do not brute-force all
combinations at once. That would cost too much time and make interpretation
messy.

Use staged optimisation instead:

1. `measurement_s`
2. `warmup_s`
3. `silence_s`
4. `cooldown_s`

Reason:

- measurement length has the strongest effect on Perfetto integration quality
- warmup affects governor stability before the measured window
- silence may hurt on Pixel because the governor can fall back to idle
- cooldown should only be kept if it measurably improves repeatability

Ready commands:

```bash
cd validation/
python run_perfetto_sweeps.py warmup --reps 5 --warmup-values 6 10 14
python run_perfetto_sweeps.py silence --reps 5 --silence-values 0 3 6
python run_perfetto_sweeps.py duration --reps 5 --duration-values 8 12 16 24
python run_perfetto_sweeps.py cooldown --reps 5 --cooldown-values 0 10 20
```

Decision rule:

- primary: lowest `mjperinf_cv_pct`
- secondary: low `mjperinf_first_last_drift_pct`
- tie-breaker: lowest total repetition time

Ready command:

```bash
cd validation/
python run_perfetto_sweeps.py duration
```

## 4. Main gaps still worth closing

- The top-level README in `validation/` was partly stale and not explicit enough
  about reproducibility expectations, especially for Perfetto.
- Archived experiment folders encode settings in their names, but not in a
  machine-readable manifest.
- The reduced sweep outputs now exist and support the default choices above.
- If stronger evidence is needed later, the same tooling can be rerun with
  `10` repetitions instead of `5`.
