#!/usr/bin/env python3
"""
Perfetto Validation — Repeatability & Sensitivity on Pixel
=============================================================
Runs ONNX models on a Pixel phone via ADB with Perfetto power-rail
tracing for:
  • Repeatability: 3 workloads × N reps  → CV analysis
  • Sensitivity:   FC / Conv scaling      → R² analysis

All timing, repetitions, model lists, and device config are in
validation_config.yaml.  Outputs standardised CSVs consumed by
analyze_validation.py.

Prerequisites:
  • Pixel connected via ADB (USB or WiFi)
  • run_onnx_arm64 already cross-compiled (NDK)
  • libonnxruntime.so available in ort_android/

Usage:
    # Run both tests with default provider from config
    python perfetto_validation.py all

    # Repeatability only
    python perfetto_validation.py repeatability

    # Sensitivity only with NNAPI
    python perfetto_validation.py sensitivity --provider nnapi

    # Custom repetitions (overrides config)
    python perfetto_validation.py repeatability --reps 5
"""

import os
import re
import sys
import time
import yaml
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from validation_metadata import write_run_manifest

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR
OUTPUT_DIR = SCRIPT_DIR / "perfetto_results"
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"

# Global config — loaded in main()
CFG: Dict = {}
PIXEL: Dict = {}          # pixel-specific config subset
ADB_SERIAL: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════

def load_config(config_path: Path) -> Dict:
    """Load YAML config and resolve paths."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Resolve repeatability workload paths from the validation-local model bundle.
    rep_workloads = {}
    for wclass, fname in cfg.get("repeatability_workloads", {}).items():
        rep_workloads[wclass] = PROJECT_ROOT / "models" / "zi_t" / fname

    # Resolve sensitivity model lists relative to the validation repo root.
    def _resolve_spec(sec: Dict) -> List[Path]:
        base = PROJECT_ROOT / sec.get("dir", "")
        models = [base / m for m in sec.get("models", [])]
        if models:
            discovered = models
        else:
            glob_pattern = sec.get("glob")
            filename_prefix = sec.get("filename_prefix")
            recursive = bool(sec.get("recursive", False))
            if not glob_pattern and not filename_prefix:
                return []

            pattern = glob_pattern or "*.onnx"
            candidates = base.rglob(pattern) if recursive else base.glob(pattern)
            discovered = [p for p in candidates if p.is_file()]
            if filename_prefix:
                discovered = [p for p in discovered if p.name.startswith(filename_prefix)]

        discovered = sorted(discovered, key=lambda p: p.name)
        limit = sec.get("limit")
        if isinstance(limit, int) and limit > 0:
            discovered = discovered[:limit]
        return discovered

    def _resolve_list(section_key: str) -> List[Path]:
        return _resolve_spec(cfg.get(section_key, {}))

    extra_groups = []
    for sec in cfg.get("sensitivity_extra_groups", []):
        test_type = sec.get("test_type")
        if not test_type:
            continue
        extra_groups.append({
            "test_type": test_type,
            "models": _resolve_spec(sec),
        })

    return {
        # Timing
        "warmup_s":           cfg["timing"]["warmup_s"],
        "silence_s":          cfg["timing"]["silence_s"],
        "measurement_s":      cfg["timing"]["measurement_s"],
        "cooldown_s":         cfg["timing"]["cooldown_s"],
        # Reps
        "reps_repeatability": cfg["reps"]["repeatability"],
        "reps_sensitivity":   cfg["reps"]["sensitivity"],
        # Pixel
        "pixel":              cfg.get("pixel", {}),
        # Models
        "repeatability_workloads":  rep_workloads,
        "sensitivity_conv_input":   _resolve_list("sensitivity_conv_input"),
        "sensitivity_conv_channel": _resolve_list("sensitivity_conv_channel"),
        "sensitivity_fc":           _resolve_list("sensitivity_fc"),
        "sensitivity_extra_groups": extra_groups,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  ADB HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def adb(cmd: str, capture: bool = True, check: bool = True) -> str:
    """Run an ADB command and return stdout."""
    serial = ADB_SERIAL or os.environ.get("ANDROID_SERIAL", "").strip()
    full = f'adb -s "{serial}" {cmd}' if serial else f"adb {cmd}"
    result = subprocess.run(
        full, shell=True, capture_output=capture, text=True,
    )
    if check and result.returncode != 0:
        stderr = result.stderr.strip() if result.stderr else ""
        raise RuntimeError(f"ADB command failed: {full}\n  {stderr}")
    return result.stdout.strip() if capture else ""


def adb_shell(cmd: str, capture: bool = True, check: bool = True) -> str:
    """Run a shell command on the device."""
    return adb(f'shell "{cmd}"', capture=capture, check=check)


def check_device():
    """Select one ADB target device and avoid multi-device ambiguity."""
    global ADB_SERIAL

    out = subprocess.run(
        "adb devices", shell=True, capture_output=True, text=True
    ).stdout
    serials: List[str] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])

    if not serials:
        print("✗ No ADB device connected.")
        print("  Connect via USB or: adb connect <IP>:5555")
        sys.exit(1)

    env_serial = os.environ.get("ANDROID_SERIAL", "").strip()
    if env_serial:
        if env_serial not in serials:
            print(f"✗ ANDROID_SERIAL is set but not connected: {env_serial}")
            print(f"  Connected devices: {', '.join(serials)}")
            sys.exit(1)
        ADB_SERIAL = env_serial
        print(f"✓ Device connected (ANDROID_SERIAL): {ADB_SERIAL}")
        return

    # If multiple transports represent the same phone, prefer IP:port serial.
    ip_serials = [s for s in serials if ":" in s and "_adb-tls-connect._tcp" not in s]
    ADB_SERIAL = ip_serials[0] if ip_serials else serials[0]
    os.environ["ANDROID_SERIAL"] = ADB_SERIAL
    if len(serials) > 1:
        print(f"⚠ Multiple devices detected: {', '.join(serials)}")
        print(f"  Auto-selected: {ADB_SERIAL}")
    print(f"✓ Device connected: {ADB_SERIAL}")


# ═══════════════════════════════════════════════════════════════════════════
#  DEVICE SETUP
# ═══════════════════════════════════════════════════════════════════════════

def setup_device():
    """Push binary, library, and models to the device."""
    dev_dir = PIXEL["device_dir"]
    binary = PIXEL["binary_name"]
    lib_path = PROJECT_ROOT / PIXEL["lib_path"]
    cpp_shared_path = lib_path.parent / "libc++_shared.so"
    binary_rel = PIXEL.get("binary_path", str(Path("device_runner") / binary))
    binary_path = PROJECT_ROOT / binary_rel

    print("\n── Setting up device ──────────────────────────────────")

    # Create directories
    adb_shell(f"mkdir -p {dev_dir}/models")

    def _remote_exists(remote_path: str) -> bool:
        out = adb_shell(f"test -f {remote_path} && echo 1 || echo 0", check=False)
        return out.strip() == "1"

    def _remote_size(remote_path: str) -> Optional[int]:
        out = adb_shell(f"stat -c%s {remote_path} 2>/dev/null || echo MISSING", check=False)
        out = out.strip()
        return int(out) if out.isdigit() else None

    def _push_if_needed(
        local_path: Path,
        remote_path: str,
        label: str,
        executable: bool = False,
        always_push: bool = False,
    ):
        local_size = local_path.stat().st_size
        remote_size = _remote_size(remote_path) if _remote_exists(remote_path) else None
        if not always_push and remote_size == local_size:
            print(f"  {label} already present, skipping push ✓")
        else:
            print(f"  Pushing {label}...", end="", flush=True)
            adb(f'push "{local_path}" {remote_path}')
            if executable:
                adb_shell(f"chmod +x {remote_path}")
            print(" ✓")

    # Push binary
    if not binary_path.exists():
        print(f"  ✗ Binary not found: {binary_path}")
        print("    Compile the Android runner first (see device_runner/build_android_runner.sh)")
        sys.exit(1)
    _push_if_needed(binary_path, f"{dev_dir}/{binary}", binary, executable=True, always_push=True)

    # Push ONNX Runtime library
    if not lib_path.exists():
        print(f"  ✗ Library not found: {lib_path}")
        sys.exit(1)
    _push_if_needed(lib_path, f"{dev_dir}/libonnxruntime.so", "libonnxruntime.so")

    # Push bundled C++ standard library required by the binary.
    if cpp_shared_path.exists():
        _push_if_needed(cpp_shared_path, f"{dev_dir}/libc++_shared.so", "libc++_shared.so")
    else:
        print("  libc++_shared.so not bundled locally, assuming device copy is usable ⚠")

    # Collect all models we need
    all_models = set()
    for mpath in CFG["repeatability_workloads"].values():
        if mpath.exists():
            all_models.add(mpath)
    for key in ("sensitivity_conv_input", "sensitivity_conv_channel", "sensitivity_fc"):
        for mpath in CFG[key]:
            if mpath.exists():
                all_models.add(mpath)
    for group in CFG.get("sensitivity_extra_groups", []):
        for mpath in group.get("models", []):
            if mpath.exists():
                all_models.add(mpath)

    print("  Checking model files on device...", flush=True)
    existing_models = set()
    listed = adb_shell(f"ls -1 {dev_dir}/models 2>/dev/null", check=False)
    for line in listed.splitlines():
        name = line.strip()
        if name:
            existing_models.add(name)

    pushed = 0
    skipped = 0
    all_models = sorted(all_models, key=lambda p: p.name)
    total_models = len(all_models)
    for idx, mpath in enumerate(all_models, start=1):
        if mpath.name in existing_models:
            skipped += 1
            if idx == 1 or idx == total_models or idx % 5 == 0:
                print(f"    Model check {idx}/{total_models}: skip {mpath.name}")
            continue
        print(f"    Model push {idx}/{total_models}: {mpath.name}", flush=True)
        adb(f'push "{mpath}" {dev_dir}/models/{mpath.name}')
        pushed += 1
    print(f"  Models ready: pushed {pushed}, skipped {skipped} ✓")
    print(f"  Device dir: {dev_dir}")


# ═══════════════════════════════════════════════════════════════════════════
#  PERFETTO CONTROL
# ═══════════════════════════════════════════════════════════════════════════

TRACE_PATH = "/data/misc/perfetto-traces/validation.perfetto-trace"
CONFIG_PATH = "/data/misc/perfetto-configs/validation_config.pbtxt"


def generate_perfetto_config(duration_ms: int) -> str:
    """Generate Perfetto text-format config for power-rail tracing."""
    perf = PIXEL.get("perfetto", {})
    buf_kb = perf.get("buffer_size_kb", 262144)
    poll_ms = perf.get("battery_poll_ms", 250)

    return f"""buffers: {{
  size_kb: {buf_kb}
}}
data_sources: {{
  config {{
    name: "android.power"
    android_power_config {{
      collect_power_rails: true
      battery_poll_ms: {poll_ms}
      battery_counters: BATTERY_COUNTER_CAPACITY_PERCENT
      battery_counters: BATTERY_COUNTER_CHARGE
      battery_counters: BATTERY_COUNTER_CURRENT
      battery_counters: BATTERY_COUNTER_VOLTAGE
    }}
  }}
}}
duration_ms: {duration_ms}
"""


# Module-level variable to track the Perfetto process PID
_perfetto_pid: Optional[str] = None


def start_perfetto(duration_ms: int):
    """Write config to device and launch Perfetto in the background.

    Perfetto --background prints its PID to stdout.  We capture it so
    stop_perfetto() can send SIGINT to the exact process (fast flush).
    """
    global _perfetto_pid
    config_text = generate_perfetto_config(duration_ms)

    # Write config to a temp file and push
    with tempfile.NamedTemporaryFile("w", suffix=".pbtxt", delete=False) as f:
        f.write(config_text)
        tmp = f.name
    try:
        adb(f'push "{tmp}" {CONFIG_PATH}')
    finally:
        os.unlink(tmp)

    # Remove old trace
    adb_shell(f"rm -f {TRACE_PATH}", check=False)

    # Kill any leftover user-started perfetto (pgrep -x = exact name match;
    # pidof falsely matches unrelated statsd threads)
    adb_shell("kill $(pgrep -x perfetto) 2>/dev/null || true", check=False)
    time.sleep(0.5)

    # Launch Perfetto in background — --background prints the PID
    out = adb_shell(
        f"perfetto --txt --config {CONFIG_PATH} --out {TRACE_PATH} "
        f"--background",
        check=False,
    )
    # Give Perfetto a moment to initialise
    time.sleep(2)

    # Capture the PID that --background printed (e.g. "21543")
    _perfetto_pid = None
    for token in out.strip().split():
        if token.isdigit():
            _perfetto_pid = token
            break

    if _perfetto_pid is None:
        # Fallback: ask the device
        _perfetto_pid = adb_shell("pgrep -x perfetto", check=False).strip().split("\n")[-1].strip()

    if _perfetto_pid and _perfetto_pid.isdigit():
        print(f"  ✓ Perfetto started (PID {_perfetto_pid})")
    else:
        _perfetto_pid = None
        print("  ⚠ Perfetto may not have started — check permissions")


def stop_perfetto():
    """Send SIGINT to Perfetto so it flushes the trace and exits quickly."""
    global _perfetto_pid
    print("  Stopping Perfetto...", end="", flush=True)

    # Give Perfetto a moment to accumulate at least one full buffer flush.
    # Without this, very short runs can produce empty traces.
    time.sleep(2)

    # Send SIGINT to the exact PID (triggers flush + clean exit)
    if _perfetto_pid:
        adb_shell(f"kill -INT {_perfetto_pid} 2>/dev/null || true", check=False)
    else:
        adb_shell("kill -INT $(pgrep -x perfetto) 2>/dev/null || true", check=False)

    # Wait for it to actually exit (flush takes 1-3 s typically)
    for _ in range(20):
        alive = adb_shell("pgrep -x perfetto", check=False).strip()
        if not alive:
            break
        time.sleep(1)
    else:
        # Force-kill if it still hasn't exited
        adb_shell("kill -9 $(pgrep -x perfetto) 2>/dev/null || true", check=False)
        time.sleep(1)

    # Verify trace file exists and is non-empty on device
    size = adb_shell(f"stat -c%s {TRACE_PATH} 2>/dev/null || echo 0", check=False).strip()
    if size == "0" or not size.isdigit():
        print(f" ⚠ trace is empty ({size} bytes)")
    else:
        print(f" ✓ done ({int(size)//1024} KB)")

    _perfetto_pid = None


def pull_trace(local_name: str = "validation.perfetto-trace") -> Path:
    """Pull the trace file from device."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    local = OUTPUT_DIR / local_name
    adb(f'pull {TRACE_PATH} "{local}"')
    print(f"  ✓ Trace → {local}")
    return local


# ═══════════════════════════════════════════════════════════════════════════
#  PARSE C++ OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def parse_model_params(filename: str) -> Dict:
    """Extract dimensions / features from model filename."""
    p: Dict = {
        "op": None, "w": None, "h": None,
        "cin": None, "cout": None,
        "inFeat": None, "outFeat": None,
        "batch_size": None,
    }
    known_prefixes = [
        "p_nchw_nhwc",
        "jai_convlr",
        "jai_convr",
        "jai_tconv",
        "jai_conv",
        "jai_ds",
        "jai_lr",
        "jai_r",
    ]
    for prefix in known_prefixes:
        if filename.startswith(prefix + "_"):
            p["op"] = prefix
            break
    if p["op"] is None:
        m = re.match(r"^([a-zA-Z]+)_", filename)
        if m:
            p["op"] = m.group(1)
    for key, pat in [
        ("batch_size", r"bs(\d+)"),
        ("w", r"w(\d+)"), ("h", r"h(\d+)"),
        ("cin", r"cin(\d+)"), ("cout", r"cout(\d+)"),
        ("inFeat", r"inFeat(\d+)"), ("outFeat", r"outFeat(\d+)"),
    ]:
        m2 = re.search(pat, filename)
        if m2:
            p[key] = int(m2.group(1))

    if p["cin"] is None:
        m2 = re.search(r"(?:^|_)i(\d+)(?:_|$)", filename)
        if m2:
            p["cin"] = int(m2.group(1))
    if p["cout"] is None:
        m2 = re.search(r"(?:^|_)o(\d+)(?:_|$)", filename)
        if m2:
            p["cout"] = int(m2.group(1))
    if p["cin"] is None:
        m2 = re.search(r"(?:^|_)c(\d+)(?:_|$)", filename)
        if m2:
            p["cin"] = int(m2.group(1))
    if p["w"] is None and p["h"] is not None and filename.startswith("p_nchw_nhwc_"):
        p["w"] = p["h"]

    macruntime = re.search(r"fc_macruntime_[A-Za-z0-9]+_gemm(\d+)\.onnx$", filename)
    if macruntime:
        gemm_count = int(macruntime.group(1))
        p["op"] = "fc"
        p["inFeat"] = 8192
        p["outFeat"] = 8192 * gemm_count
        p["gemm_count"] = gemm_count
    return p


def compute_mac_count(params: Dict) -> int:
    """Estimate MAC count from parsed model parameters."""
    op = (params.get("op") or "").lower()
    if op in ("conv", "tconv", "jai_conv", "jai_tconv", "jai_convr", "jai_convlr"):
        w = params.get("w") or 1
        h = params.get("h") or 1
        cin = params.get("cin") or 1
        cout = params.get("cout") or 1
        k = 3
        return w * h * k * k * cin * cout
    elif op in ("jai_ds",):
        w = params.get("w") or 1
        h = params.get("h") or 1
        cin = params.get("cin") or 1
        cout = params.get("cout") or 1
        k = 3
        return (w * h * k * k * cin) + (w * h * cin * cout)
    elif op in ("fc", "linear"):
        batch = params.get("batch_size") or 1
        inf = params.get("inFeat") or params.get("cin") or 1
        outf = params.get("outFeat") or params.get("cout") or 1
        return batch * inf * outf
    elif op in ("jai_r", "jai_lr", "relu", "ps", "p_nchw_nhwc"):
        w = params.get("w") or 1
        h = params.get("h") or 1
        c = params.get("cin") or 1
        return w * h * c
    else:
        w = params.get("w") or 1
        h = params.get("h") or 1
        c = params.get("cin") or 1
        return w * h * c


def parse_cpp_output(stdout: str) -> Optional[Dict]:
    """Parse the C++ benchmark binary's stdout.

    Returns dict with:
      runtime_s, num_inferences, usperinf, throughput
    """
    result: Dict = {}

    # Total execution time: 9 seconds
    m = re.search(r"Total execution time:\s*(\d+)", stdout)
    if m:
        result["runtime_s"] = int(m.group(1))

    # Benchmark inferences: 886019
    m = re.search(r"Benchmark inferences:\s*(\d+)", stdout)
    if m:
        result["num_inferences"] = int(m.group(1))

    # Average per inference: 0.000130 seconds
    m = re.search(r"Average per inference:\s*([0-9.]+)", stdout)
    if m:
        result["usperinf"] = float(m.group(1)) * 1e6  # sec → μs

    # Throughput: 7686.7 inferences/second
    m = re.search(r"Throughput:\s*([0-9.]+)", stdout)
    if m:
        result["throughput"] = float(m.group(1))

    # CLOCK_BOOTTIME timestamps for measurement phase (same clock as Perfetto)
    m = re.search(r"MEAS_START_BOOT_MS:\s*(\d+)", stdout)
    if m:
        result["meas_start_boot_ms"] = int(m.group(1))
    m = re.search(r"MEAS_END_BOOT_MS:\s*(\d+)", stdout)
    if m:
        result["meas_end_boot_ms"] = int(m.group(1))

    if "num_inferences" not in result or result["num_inferences"] == 0:
        return None
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  POWER EXTRACTION  (from Perfetto trace via trace_processor)
# ═══════════════════════════════════════════════════════════════════════════

def check_trace_processor() -> List[str]:
    """Find trace_processor binary. Returns command list to invoke it."""
    # Check for the Python bootstrapper (downloaded via get.perfetto.dev)
    tp_script = SCRIPT_DIR / "trace_processor"
    if tp_script.exists():
        return ["python3", str(tp_script)]

    # Check if trace_processor_shell is on PATH
    tp = shutil.which("trace_processor_shell")
    if tp:
        return [tp]

    # Check common locations
    for candidate in [
        Path.home() / "trace_processor_shell",
        PROJECT_ROOT / "trace_processor_shell",
    ]:
        if candidate.exists():
            return [str(candidate)]

    print("  ⚠ trace_processor not found.")
    print("    Download from: https://get.perfetto.dev/trace_processor")
    print("    Or: curl -LO https://get.perfetto.dev/trace_processor && chmod +x trace_processor")
    print("")
    print("    Alternatively, open the trace in https://ui.perfetto.dev/,")
    print("    run the SQL query, and export as TSV.")
    return []


POWER_QUERY = """
SELECT
  ts / 1000000 as time_ms,
  counter_track.name as rail,
  counter.value as energy_uws
FROM counter
JOIN counter_track ON counter.track_id = counter_track.id
WHERE counter_track.name LIKE 'power.rails.%'
ORDER BY ts
"""


BATTERY_COUNTER_QUERY = """
SELECT
  ts / 1000000.0 as time_ms,
  counter_track.name as track,
  counter.value as value
FROM counter
JOIN counter_track ON counter.track_id = counter_track.id
WHERE counter_track.name IN (
  'batt.capacity_pct',
  'batt.charge_uah',
  'batt.current_ua',
  'batt.voltage_uv'
)
ORDER BY ts
"""


def _run_trace_query(
    trace_path: Path,
    query: str,
    *,
    numeric_cols: List[str],
    label: str,
    verbose: bool = True,
) -> Optional[pd.DataFrame]:
    """Run a trace_processor SQL query and return the result as a DataFrame."""
    tp_cmd = check_trace_processor()
    if not tp_cmd:
        if verbose:
            print(f"  ⚠ trace_processor unavailable for {label} extraction")
        return None

    try:
        result = subprocess.run(
            tp_cmd + [str(trace_path), "-Q", query],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            if verbose:
                print(f"  ⚠ trace_processor failed during {label} extraction: {result.stderr[:200]}")
            return None

        from io import StringIO
        csv_lines = [l for l in result.stdout.splitlines()
                     if not l.startswith("[") and not l.startswith("column")]
        csv_text = "\n".join(csv_lines)
        if not csv_text.strip():
            if verbose:
                print(f"  ⚠ No {label} data in trace")
            return None

        df = pd.read_csv(StringIO(csv_text))
        df.columns = [c.strip().strip('"') for c in df.columns]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=numeric_cols)
        if verbose:
            print(f"  ✓ Extracted {len(df)} {label} samples from trace")
        return df

    except Exception as e:
        if verbose:
            print(f"  ⚠ {label} extraction failed: {e}")
        return None


def extract_power_from_trace(trace_path: Path, *, verbose: bool = True) -> Optional[pd.DataFrame]:
    """Use trace_processor to extract power rail data from a Perfetto trace.

    Perfetto power.rails.* counters are cumulative energy in microwatt-seconds.
    Returns DataFrame with columns: time_ms, rail, energy_uws
    """
    df = _run_trace_query(
        trace_path,
        POWER_QUERY,
        numeric_cols=["time_ms", "energy_uws"],
        label="power",
        verbose=verbose,
    )
    if df is not None:
        return df
    return _load_manual_tsv()


def extract_battery_counters_from_trace(
    trace_path: Path,
    *,
    verbose: bool = True,
) -> Optional[pd.DataFrame]:
    """Extract Perfetto battery counters from a trace.

    Returns a long-form DataFrame with columns: time_ms, track, value
    where track is one of batt.capacity_pct, batt.charge_uah,
    batt.current_ua, batt.voltage_uv.
    """
    return _run_trace_query(
        trace_path,
        BATTERY_COUNTER_QUERY,
        numeric_cols=["time_ms", "value"],
        label="battery counter",
        verbose=verbose,
    )


def _load_manual_tsv() -> Optional[pd.DataFrame]:
    """Prompt user to provide a TSV exported from Perfetto UI."""
    tsv_path = OUTPUT_DIR / "data_export.tsv"
    if tsv_path.exists():
        print(f"  Loading manual export: {tsv_path}")
        df = pd.read_csv(tsv_path, sep="\t")
        # Normalise column names
        cols = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
        df = df.rename(columns=cols)
        if "time_sec" in df.columns:
            df["time_ms"] = df["time_sec"] * 1000
        if "power_mw" in df.columns:
            # Perfetto UI exports are actually in nanowatts despite the label
            df["power_nw"] = df["power_mw"]
        return df
    else:
        print(f"  ⚠ No trace_processor and no manual TSV at {tsv_path}")
        print(f"    Open the trace in https://ui.perfetto.dev/ and export power data.")
        return None


def _prepare_counter_series(counter_df: pd.DataFrame, track_name: str) -> Optional[pd.DataFrame]:
    """Return one counter track as a deduplicated time/value series."""
    track_df = counter_df[counter_df["track"] == track_name].copy()
    if track_df.empty:
        return None
    track_df = track_df.sort_values("time_ms").drop_duplicates(subset=["time_ms"], keep="last")
    if len(track_df) < 2:
        return None
    return track_df[["time_ms", "value"]].reset_index(drop=True)


def _interpolate_counter_value(track_df: Optional[pd.DataFrame], time_ms: float) -> Optional[float]:
    """Interpolate one counter series at an exact timestamp."""
    if track_df is None or track_df.empty:
        return None
    times = track_df["time_ms"].to_numpy(dtype=float)
    values = track_df["value"].to_numpy(dtype=float)
    if time_ms < times[0] or time_ms > times[-1]:
        return None
    return float(np.interp(time_ms, times, values))


def _counter_window_times(track_df: Optional[pd.DataFrame], start_ms: float, end_ms: float) -> Optional[np.ndarray]:
    """Build a sorted time grid over the requested window for one counter track."""
    if track_df is None or track_df.empty:
        return None
    times = track_df["time_ms"].to_numpy(dtype=float)
    if start_ms < times[0] or end_ms > times[-1]:
        return None
    mask = (times >= start_ms) & (times <= end_ms)
    window_times = np.unique(np.concatenate(([start_ms, end_ms], times[mask])))
    if len(window_times) < 2:
        return None
    return window_times


def compute_battery_metrics_for_window(
    battery_df: pd.DataFrame,
    trace_start_ms: float,
    trace_end_ms: float,
    *,
    verbose: bool = True,
) -> Dict:
    """Compute mAh / battery-% metrics from Perfetto battery counters."""
    if battery_df.empty:
        return {
            "perfetto_batt_n_samples": 0,
            "perfetto_batt_charge_delta_uah": np.nan,
            "perfetto_batt_discharge_mah": np.nan,
            "perfetto_batt_capacity_start_pct": np.nan,
            "perfetto_batt_capacity_end_pct": np.nan,
            "perfetto_batt_capacity_drop_pct": np.nan,
            "perfetto_batt_avg_voltage_v": np.nan,
            "perfetto_batt_energy_j": np.nan,
            "perfetto_batt_vi_energy_j": np.nan,
            "perfetto_batt_power_w": np.nan,
        }

    charge_df = _prepare_counter_series(battery_df, "batt.charge_uah")
    current_df = _prepare_counter_series(battery_df, "batt.current_ua")
    voltage_df = _prepare_counter_series(battery_df, "batt.voltage_uv")
    capacity_df = _prepare_counter_series(battery_df, "batt.capacity_pct")

    charge_start = _interpolate_counter_value(charge_df, trace_start_ms)
    charge_end = _interpolate_counter_value(charge_df, trace_end_ms)
    capacity_start = _interpolate_counter_value(capacity_df, trace_start_ms)
    capacity_end = _interpolate_counter_value(capacity_df, trace_end_ms)

    charge_delta_uah = np.nan
    discharge_mah = np.nan
    if charge_start is not None and charge_end is not None:
        charge_delta_uah = max(charge_start - charge_end, 0.0)
        discharge_mah = charge_delta_uah / 1000.0

    capacity_drop_pct = np.nan
    if capacity_start is not None and capacity_end is not None:
        capacity_drop_pct = max(capacity_start - capacity_end, 0.0)

    combined_times = None
    current_times = _counter_window_times(current_df, trace_start_ms, trace_end_ms)
    voltage_times = _counter_window_times(voltage_df, trace_start_ms, trace_end_ms)
    if current_times is not None and voltage_times is not None:
        combined_times = np.unique(np.concatenate((current_times, voltage_times)))

    avg_voltage_v = np.nan
    energy_vi_j = np.nan
    avg_power_w = np.nan
    if combined_times is not None and len(combined_times) >= 2:
        current_values = np.interp(
            combined_times,
            current_df["time_ms"].to_numpy(dtype=float),
            current_df["value"].to_numpy(dtype=float),
        )
        voltage_values = np.interp(
            combined_times,
            voltage_df["time_ms"].to_numpy(dtype=float),
            voltage_df["value"].to_numpy(dtype=float),
        )
        times_s = combined_times / 1000.0
        duration_s = (trace_end_ms - trace_start_ms) / 1000.0
        power_w = (np.abs(current_values) * voltage_values) / 1e12
        energy_vi_j = float(np.trapezoid(power_w, times_s))
        avg_power_w = energy_vi_j / duration_s if duration_s > 0 else np.nan
        avg_voltage_v = float(np.trapezoid(voltage_values / 1e6, times_s) / duration_s) if duration_s > 0 else np.nan

    energy_charge_j = np.nan
    if not np.isnan(charge_delta_uah) and not np.isnan(avg_voltage_v):
        energy_charge_j = charge_delta_uah * 3.6e-3 * avg_voltage_v

    n_samples = int(
        ((battery_df["time_ms"] >= trace_start_ms) & (battery_df["time_ms"] <= trace_end_ms)).sum()
    )
    if verbose:
        print(
            f"    Battery counters: ΔQ={charge_delta_uah if not np.isnan(charge_delta_uah) else float('nan'):.1f} μAh, "
            f"drop={capacity_drop_pct if not np.isnan(capacity_drop_pct) else float('nan'):.3f} %, "
            f"V_avg={avg_voltage_v if not np.isnan(avg_voltage_v) else float('nan'):.3f} V"
        )
        if not np.isnan(energy_charge_j):
            print(
                f"    Battery-derived: {discharge_mah:.4f} mAh, "
                f"E_charge={energy_charge_j:.4f} J, E_vi={energy_vi_j:.4f} J"
            )

    return {
        "perfetto_batt_n_samples": n_samples,
        "perfetto_batt_charge_delta_uah": charge_delta_uah,
        "perfetto_batt_discharge_mah": discharge_mah,
        "perfetto_batt_capacity_start_pct": capacity_start if capacity_start is not None else np.nan,
        "perfetto_batt_capacity_end_pct": capacity_end if capacity_end is not None else np.nan,
        "perfetto_batt_capacity_drop_pct": capacity_drop_pct,
        "perfetto_batt_avg_voltage_v": avg_voltage_v,
        "perfetto_batt_energy_j": energy_charge_j,
        "perfetto_batt_vi_energy_j": energy_vi_j,
        "perfetto_batt_power_w": avg_power_w,
    }


def compute_energy_for_window(
    power_df: pd.DataFrame,
    trace_start_ms: float,
    trace_end_ms: float,
    rails: List[str],
) -> Dict:
    """Compute energy (J) from cumulative μWs counters for a time window.

    Perfetto ``power.rails.*`` counters are cumulative energy. The most
    accurate way to estimate energy in a sub-window is to interpolate the
    cumulative counter at the exact window boundaries, then subtract.

    Using the nearest outside samples directly can overestimate short windows
    badly when rail updates are sparse, because the delta spans longer than the
    requested window while still being divided by the requested duration.

    Convert μWs → J: ÷ 1e6 (μWs = 10⁻⁶ W·s = 10⁻⁶ J)
    """
    df = power_df.copy()

    # Filter to configured rails
    if rails:
        mask = df["rail"].apply(
            lambda r: any(sub in str(r) for sub in rails)
        )
        df = df[mask]

    # Deduplicate: drop rows with identical (rail, time_ms, energy_uws)
    df = df.drop_duplicates(subset=["rail", "time_ms", "energy_uws"])

    print(f"    ⏱ Window: {trace_start_ms:.0f} – {trace_end_ms:.0f} ms (boot-relative)")
    print(f"    📊 Trace data range: {df['time_ms'].min():.0f} – "
          f"{df['time_ms'].max():.0f} ms")

    if df.empty:
        return {"power_w": 0, "energy_j": 0}

    # For each rail: interpolate cumulative energy at the exact window edges.
    total_energy_uws = 0.0
    for rail_name, rdf in df.groupby("rail"):
        rdf = rdf.sort_values("time_ms").reset_index(drop=True)
        rdf = rdf.drop_duplicates(subset=["time_ms"], keep="last")

        if len(rdf) < 2:
            print(f"      {rail_name}: <2 samples, skipped")
            continue

        times = rdf["time_ms"].to_numpy(dtype=float)
        values = rdf["energy_uws"].to_numpy(dtype=float)

        min_t = times[0]
        max_t = times[-1]
        if trace_start_ms < min_t or trace_end_ms > max_t:
            overlap = rdf[
                (rdf["time_ms"] >= trace_start_ms - 2000) &
                (rdf["time_ms"] <= trace_end_ms + 2000)
            ]
            if len(overlap) >= 2:
                times = overlap["time_ms"].to_numpy(dtype=float)
                values = overlap["energy_uws"].to_numpy(dtype=float)
                min_t = times[0]
                max_t = times[-1]
            else:
                print(f"      {rail_name}: insufficient boundary coverage, skipped")
                continue

        start_val = np.interp(trace_start_ms, times, values)
        end_val = np.interp(trace_end_ms, times, values)
        delta = max(end_val - start_val, 0.0)
        n_between = int(((times >= trace_start_ms) & (times <= trace_end_ms)).sum())
        total_energy_uws += delta

        print(
            f"      {rail_name}: {n_between} samples "
            f"(interp within [{min_t:.0f}–{max_t:.0f}]), "
            f"Δ={delta:.0f} μWs ({delta/1e6:.4f} J)"
        )

    energy_j = total_energy_uws / 1e6  # μWs → J
    duration_s = (trace_end_ms - trace_start_ms) / 1000.0
    avg_power_w = energy_j / duration_s if duration_s > 0 else 0

    return {
        "power_w": avg_power_w,
        "energy_j": energy_j,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  BENCHMARK ONE MODEL
# ═══════════════════════════════════════════════════════════════════════════

def benchmark_single(model_name: str, provider: str) -> Optional[Dict]:
    """Run one model on the device and return parsed metrics.

    Does NOT handle Perfetto — that's managed at a higher level to avoid
    start/stop overhead per model.

    Returns: dict with runtime_s, num_inferences, usperinf,
             meas_start_boot_ms, meas_end_boot_ms (CLOCK_BOOTTIME, same as Perfetto)
    """
    dev_dir = PIXEL["device_dir"]
    binary = PIXEL["binary_name"]

    warmup = CFG["warmup_s"]
    silence = CFG["silence_s"]
    meas = CFG["measurement_s"]

    nnapi_flag = "--nnapi" if provider == "nnapi" else ""
    cpu_cluster = PIXEL.get("cpu_cluster", "all")
    cluster_flag = f"--cpu-cluster {cpu_cluster}" if cpu_cluster != "all" else ""

    cmd = (
        f"cd {dev_dir} && LD_LIBRARY_PATH=. ./{binary} "
        f"models/{model_name} {nnapi_flag} {cluster_flag} "
        f"--warmup {warmup} --silence {silence} --benchmark {meas}"
    )

    # The C++ binary now prints CLOCK_BOOTTIME timestamps directly,
    # so we no longer need to compute epoch↔boot offsets via ADB.
    stdout = adb_shell(cmd, check=False)

    result = parse_cpp_output(stdout)
    if result is None:
        print(f"\n    ✗ C++ binary output:\n{stdout[:500]}")
        return None

    return result


# ═══════════════════════════════════════════════════════════════════════════
#  REPEATABILITY
# ═══════════════════════════════════════════════════════════════════════════

def run_repeatability(provider: str, reps: int, workload_classes: Optional[List[str]] = None):
    """Run workloads × reps.  For each rep, run Perfetto for the
    measurement phase and compute energy from the trace."""
    rows = []
    cooldown = CFG["cooldown_s"]
    rails = PIXEL.get("power_rails", [])

    selected = list(CFG["repeatability_workloads"].items())
    if workload_classes:
        wanted = set(workload_classes)
        selected = [(wc, mpath) for wc, mpath in selected if wc in wanted]
        missing = wanted.difference({wc for wc, _ in selected})
        for wc in sorted(missing):
            print(f"  ⚠ Unknown workload class '{wc}', skipping")

    for idx, (wclass, mpath) in enumerate(selected):
        if not mpath.exists():
            print(f"  ⚠  {mpath.name} not found locally, skipping")
            continue
        model_name = mpath.name

        # Cool down between workload classes so the CPU governor resets
        if idx > 0:
            print(f"\n  ── Cooling {cooldown}s between workload classes ──")
            time.sleep(cooldown)

        print(f"\n{'='*60}")
        print(f"  Repeatability — {wclass} — {provider}")
        print(f"  Model: {model_name}  |  Reps: {reps}")
        print(f"{'='*60}")

        for r in range(1, reps + 1):
            print(f"\n  Rep {r}/{reps}")

            # Estimate total duration for Perfetto
            total_run_s = CFG["warmup_s"] + CFG["silence_s"] + CFG["measurement_s"]
            perfetto_duration_ms = (total_run_s + 10) * 1000  # extra buffer

            # Start Perfetto
            start_perfetto(perfetto_duration_ms)

            # Run benchmark
            print(f"    Running {model_name}...", end="", flush=True)
            res = benchmark_single(model_name, provider)
            if res is None:
                print(" FAILED")
                stop_perfetto()
                continue
            print(f" usperinf={res['usperinf']:.1f}")

            # Stop Perfetto & pull trace
            stop_perfetto()
            trace = pull_trace(f"rep_{wclass}_{provider}_{r}.perfetto-trace")

            # Extract energy from the measurement window
            # Use CLOCK_BOOTTIME timestamps printed by C++ binary (exact, no ADB drift)
            meas_start_boot = res["meas_start_boot_ms"]
            meas_end_boot = res["meas_end_boot_ms"]

            power_df = extract_power_from_trace(trace)
            battery_df = extract_battery_counters_from_trace(trace)
            if power_df is not None and not power_df.empty:
                energy = compute_energy_for_window(
                    power_df, meas_start_boot, meas_end_boot, rails
                )
            else:
                energy = {"power_w": 0, "energy_j": 0}
            if battery_df is not None and not battery_df.empty:
                battery = compute_battery_metrics_for_window(
                    battery_df, meas_start_boot, meas_end_boot
                )
            else:
                battery = compute_battery_metrics_for_window(
                    pd.DataFrame(), meas_start_boot, meas_end_boot
                )

            n_inf = res["num_inferences"]
            energy_j = energy["energy_j"]
            mjperinf = (energy_j / n_inf) * 1000 if n_inf > 0 else 0

            print(f"    E={energy_j:.4f}J  power={energy['power_w']:.2f}W  "
                  f"mJ/inf={mjperinf:.3f}")

            rows.append({
                "platform": "pixel_perfetto",
                "provider": provider,
                "model": model_name,
                "workload_class": wclass,
                "rep": r,
                "runtime_s": res.get("runtime_s", 0),
                "energy_j": energy_j,
                "usperinf": res["usperinf"],
                "mjperinf": mjperinf,
                "num_inferences": n_inf,
                "power_w": energy["power_w"],
                "meas_start_boot_ms": res["meas_start_boot_ms"],
                "meas_end_boot_ms": res["meas_end_boot_ms"],
                **battery,
            })

            # Cooldown
            if r < reps:
                print(f"    Cooling for {cooldown}s...", end="", flush=True)
                time.sleep(cooldown)
                print(" ready")

    df = pd.DataFrame(rows)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  SENSITIVITY
# ═══════════════════════════════════════════════════════════════════════════

def run_sensitivity(
    provider: str,
    reps: int,
    test_types: Optional[List[str]] = None,
):
    """Run scaling tests.  Each model × rep gets its own Perfetto trace."""
    rows = []
    cooldown = CFG["cooldown_s"]
    rails = PIXEL.get("power_rails", [])

    tests = {
        "conv_input":   CFG["sensitivity_conv_input"],
        "conv_channel": CFG["sensitivity_conv_channel"],
        "fc_params":    CFG["sensitivity_fc"],
    }
    for group in CFG.get("sensitivity_extra_groups", []):
        tests[group["test_type"]] = group.get("models", [])

    if test_types:
        wanted = set(test_types)
        tests = {tname: models for tname, models in tests.items() if tname in wanted}
        missing = wanted.difference(tests.keys())
        for tname in sorted(missing):
            print(f"  ⚠ Unknown test type '{tname}', skipping")

    for tidx, (tname, models) in enumerate(tests.items()):
        if not models:
            print(f"  ⚠  No models for {tname}, skipping")
            continue
        # Cool down between test types
        if tidx > 0:
            print(f"\n  ── Cooling {cooldown}s between test types ──")
            time.sleep(cooldown)
        print(f"\n{'='*60}")
        print(f"  Sensitivity — {tname} — {provider}")
        print(f"  Models: {len(models)}  |  Reps/model: {reps}")
        print(f"{'='*60}")

        for midx, mpath in enumerate(models):
            mpath = Path(mpath)
            if not mpath.exists():
                print(f"    ⚠ {mpath.name} not found locally")
                continue

            model_name = mpath.name
            params = parse_model_params(model_name)
            macs = compute_mac_count(params)

            for r in range(1, reps + 1):
                print(f"\n  {model_name}  rep {r}/{reps}")

                total_run_s = CFG["warmup_s"] + CFG["silence_s"] + CFG["measurement_s"]
                perfetto_duration_ms = (total_run_s + 10) * 1000

                start_perfetto(perfetto_duration_ms)

                print(f"    Running...", end="", flush=True)
                res = benchmark_single(model_name, provider)
                if res is None:
                    print(" FAILED")
                    stop_perfetto()
                    continue
                print(f" usperinf={res['usperinf']:.1f}")

                stop_perfetto()
                trace = pull_trace(f"sens_{tname}_{model_name}_{provider}_r{r}.perfetto-trace")

                # Use CLOCK_BOOTTIME timestamps printed by C++ binary (exact, no ADB drift)
                meas_start_boot = res["meas_start_boot_ms"]
                meas_end_boot = res["meas_end_boot_ms"]

                power_df = extract_power_from_trace(trace)
                battery_df = extract_battery_counters_from_trace(trace)
                if power_df is not None and not power_df.empty:
                    energy = compute_energy_for_window(
                        power_df, meas_start_boot, meas_end_boot, rails
                    )
                else:
                    energy = {"power_w": 0, "energy_j": 0}
                if battery_df is not None and not battery_df.empty:
                    battery = compute_battery_metrics_for_window(
                        battery_df, meas_start_boot, meas_end_boot
                    )
                else:
                    battery = compute_battery_metrics_for_window(
                        pd.DataFrame(), meas_start_boot, meas_end_boot
                    )

                n_inf = res["num_inferences"]
                energy_j = energy["energy_j"]
                mjperinf = (energy_j / n_inf) * 1000 if n_inf > 0 else 0

                print(f"    E={energy_j:.4f}J  mJ/inf={mjperinf:.3f}")

                # Determine parameter_value for the test axis
                if tname == "conv_input":
                    pval = (params.get("w") or 0) * (params.get("h") or 0)
                elif tname == "conv_channel":
                    pval = (params.get("cin") or 1) * (params.get("cout") or 1)
                elif tname == "fc_params":
                    pval = (params.get("inFeat") or 1) * (params.get("outFeat") or 1)
                else:
                    pval = macs

                rows.append({
                    "platform": "pixel_perfetto",
                    "provider": provider,
                    "test_type": tname,
                    "model": model_name,
                    "parameter_value": pval,
                    "mac_count": macs,
                    "rep": r,
                    "runtime_s": res.get("runtime_s", 0),
                    "energy_j": energy_j,
                    "usperinf": res["usperinf"],
                    "mjperinf": mjperinf,
                    "num_inferences": n_inf,
                    "power_w": energy["power_w"],
                    "meas_start_boot_ms": res["meas_start_boot_ms"],
                    "meas_end_boot_ms": res["meas_end_boot_ms"],
                    **battery,
                })

                if r < reps:
                    print(f"    Cooling for {cooldown}s...", end="", flush=True)
                    time.sleep(cooldown)
                    print(" ready")

            # Cool down between models within a test type
            if midx < len(models) - 1:
                print(f"    ── Cooling {cooldown}s between models ──")
                time.sleep(cooldown)

    df = pd.DataFrame(rows)
    return df


def build_sensitivity_power_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise sensitivity results to one row per model/provider.

    Output units:
      avg_power     -> W
      runtimeperinf -> us
      energyperinf  -> mJ
    """
    columns = [
        "filename",
        "hardware_provider",
        "avg_power",
        "runtimeperinf",
        "energyperinf",
        "num_reps",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        df.groupby(["provider", "model"], as_index=False)
        .agg(
            avg_power=("power_w", "mean"),
            runtimeperinf=("usperinf", "mean"),
            energyperinf=("mjperinf", "mean"),
            num_reps=("rep", "count"),
        )
        .rename(columns={
            "provider": "hardware_provider",
            "model": "filename",
        })
        .sort_values(["hardware_provider", "filename"])
        .reset_index(drop=True)
    )

    return summary[columns]


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global CFG, PIXEL, OUTPUT_DIR

    parser = argparse.ArgumentParser(
        description="Perfetto validation (Pixel): repeatability & sensitivity",
    )
    parser.add_argument(
        "mode",
        choices=["repeatability", "sensitivity", "all"],
        help="Which validation suite to run",
    )
    parser.add_argument(
        "--provider", nargs="+", default=None,
        choices=["cpu", "nnapi"],
        help="Execution provider(s): cpu, nnapi. Defaults to config value.",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Path to validation_config.yaml",
    )
    parser.add_argument(
        "--reps", type=int, default=None,
        help="Override repetitions from config",
    )
    parser.add_argument(
        "--warmup-s", type=int, default=None,
        help="Override warmup seconds from config",
    )
    parser.add_argument(
        "--silence-s", type=int, default=None,
        help="Override silence seconds from config",
    )
    parser.add_argument(
        "--measurement-s", type=int, default=None,
        help="Override measurement seconds from config",
    )
    parser.add_argument(
        "--cooldown-s", type=int, default=None,
        help="Override cooldown seconds from config",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Directory for traces, CSVs, and manifests",
    )
    parser.add_argument(
        "--workload", nargs="+", default=None,
        choices=["small", "medium", "heavy"],
        help="Repeatability only: limit to one or more workload classes",
    )
    parser.add_argument(
        "--test-type", nargs="+", default=None,
        help="Sensitivity only: limit to one or more test types",
    )
    args = parser.parse_args()

    # Load config
    if not args.config.exists():
        print(f"✗ Config not found: {args.config}")
        sys.exit(1)
    CFG = load_config(args.config)
    for arg_name, cfg_key in (
        ("warmup_s", "warmup_s"),
        ("silence_s", "silence_s"),
        ("measurement_s", "measurement_s"),
        ("cooldown_s", "cooldown_s"),
    ):
        override = getattr(args, arg_name)
        if override is not None:
            CFG[cfg_key] = override
    PIXEL = CFG["pixel"]
    OUTPUT_DIR = args.output_dir.resolve()
    print(f"✓ Config loaded: {args.config.name}")
    print(f"  Timing: {CFG['warmup_s']}s warmup + {CFG['silence_s']}s silence "
          f"+ {CFG['measurement_s']}s measurement + {CFG['cooldown_s']}s cooldown")
    print(f"  Output dir: {OUTPUT_DIR}")

    # Handle provider(s)
    if args.provider:
        providers = args.provider if isinstance(args.provider, list) else [args.provider]
    else:
        providers = [PIXEL.get("provider", "cpu")]
    print(f"  Provider(s): {', '.join(providers)}")
    if args.workload:
        print(f"  Repeatability workloads: {', '.join(args.workload)}")
    if args.test_type:
        print(f"  Sensitivity test types: {', '.join(args.test_type)}")

    # Check device
    check_device()

    # Setup device (push binary + models)
    setup_device()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode in ("repeatability", "all"):
        reps = args.reps or CFG["reps_repeatability"]
        all_dfs = []
        for provider in providers:
            df = run_repeatability(provider, reps=reps, workload_classes=args.workload)
            all_dfs.append(df)
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            out_csv = OUTPUT_DIR / "repeatability_results.csv"
            combined.to_csv(out_csv, index=False)
            print(f"\n✓ Repeatability results → {out_csv}")
            manifest = write_run_manifest(
                OUTPUT_DIR,
                script_name=Path(__file__).name,
                mode="repeatability",
                providers=providers,
                config_path=args.config,
                config=CFG,
                extra={
                    "adb_serial": ADB_SERIAL,
                    "device_dir": PIXEL.get("device_dir"),
                    "results_csv": str(out_csv.resolve()),
                    "reps": reps,
                    "workload_filter": args.workload or ["small", "medium", "heavy"],
                    "trace_processor_present": bool(check_trace_processor()),
                },
            )
            print(f"✓ Run manifest → {manifest}")

    if args.mode in ("sensitivity", "all"):
        reps = args.reps or CFG["reps_sensitivity"]
        all_dfs = []
        for provider in providers:
            df = run_sensitivity(provider, reps=reps, test_types=args.test_type)
            all_dfs.append(df)
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            out_csv = OUTPUT_DIR / "sensitivity_results.csv"
            combined.to_csv(out_csv, index=False)
            print(f"\n✓ Sensitivity results → {out_csv}")
            report_csv = OUTPUT_DIR / "sensitivity_power_report.csv"
            report_df = build_sensitivity_power_report(combined)
            report_df.to_csv(report_csv, index=False)
            print(f"✓ Power report → {report_csv}")
            manifest = write_run_manifest(
                OUTPUT_DIR,
                script_name=Path(__file__).name,
                mode="sensitivity",
                providers=providers,
                config_path=args.config,
                config=CFG,
                extra={
                    "adb_serial": ADB_SERIAL,
                    "device_dir": PIXEL.get("device_dir"),
                    "results_csv": str(out_csv.resolve()),
                    "report_csv": str(report_csv.resolve()),
                    "reps": reps,
                    "test_type_filter": args.test_type or ["conv_input", "conv_channel", "fc_params"],
                    "trace_processor_present": bool(check_trace_processor()),
                },
            )
            print(f"✓ Run manifest → {manifest}")

    print("\n" + "=" * 60)
    print("  Done.  Run  python analyze_validation.py  for metrics & plots.")
    print("=" * 60)


if __name__ == "__main__":
    main()
