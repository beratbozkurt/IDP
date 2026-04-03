#!/usr/bin/env python3
"""
Batterystats Validation — Repeatability & Sensitivity on Pixel
===============================================================
Uses battery sysfs polling (voltage × current integration) for energy
measurement instead of Perfetto power-rail tracing.  This provides a
second independent validation method for the Pixel.

Energy methods (in order of precision):
  • Primary:   V×I integration from /sys/class/power_supply/battery/
               (current_now × voltage_now sampled at ~2.5 Hz)
  • Secondary: charge_counter Coulomb-counting delta × avg voltage
               (coarse: ~5 mAh steps on Pixel 9 → ~75 J per step)
  • Tertiary:  dumpsys batterystats Discharge mAh (coarsest, for reference)

Key differences vs Perfetto method:
  • Measures TOTAL device power (no per-rail breakdown)
  • ~2.5 Hz sampling (vs ~1 Hz Perfetto ODPM)
  • Includes system background power (WiFi, modem, display, etc.)

Uses the same C++ benchmark binary, config, and ADB setup.

Prerequisites:
  • Pixel connected via ADB (USB or WiFi)
  • run_onnx_arm64 already cross-compiled (NDK)
  • libonnxruntime.so available in ort_android/

Usage:
    python batterystats_validation.py all
    python batterystats_validation.py repeatability --provider cpu nnapi
    python batterystats_validation.py sensitivity --reps 5
"""

import os
import re
import sys
import time
import yaml
import argparse
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from validation_metadata import write_run_manifest

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "batterystats_results"
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"

# Global config — loaded in main()
CFG: Dict = {}
PIXEL: Dict = {}
ADB_SERIAL: str = ""  # Set by check_device()


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════

def load_config(config_path: Path) -> Dict:
    """Load YAML config and resolve paths."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Resolve repeatability workload paths
    rep_workloads = {}
    for wclass, fname in cfg.get("repeatability_workloads", {}).items():
        rep_workloads[wclass] = PROJECT_ROOT / "models" / "zi_t" / fname

    # Resolve sensitivity model lists
    def _resolve_list(section_key: str) -> List[Path]:
        sec = cfg.get(section_key, {})
        base = PROJECT_ROOT / sec.get("dir", "")
        return [base / m for m in sec.get("models", [])]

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
    }


# ═══════════════════════════════════════════════════════════════════════════
#  ADB HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def adb(cmd: str, capture: bool = True, check: bool = True) -> str:
    """Run an ADB command and return stdout."""
    serial_flag = f'-s "{ADB_SERIAL}" ' if ADB_SERIAL else ""
    full = f"adb {serial_flag}{cmd}"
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
    """Verify that at least one ADB device is connected.
    
    If multiple transports exist (e.g., IP:port + mDNS alias), auto-selects
    the primary serial (preferring IP:port over mDNS names).
    """
    global ADB_SERIAL
    out = adb("devices")
    lines = [l for l in out.splitlines()[1:] if l.strip() and "device" in l]
    if not lines:
        print("✗ No ADB device connected.")
        print("  Connect via USB or: adb connect <IP>:5555")
        sys.exit(1)
    
    serials = [l.split()[0] for l in lines]
    if len(serials) > 1:
        # Multiple transports for same device (e.g., IP:port + mDNS alias)
        # Prefer IP:port over mDNS names (which contain ._adb-tls-connect._tcp)
        ip_serials = [s for s in serials if ":" in s and "_adb-tls-connect._tcp" not in s]
        ADB_SERIAL = ip_serials[0] if ip_serials else serials[0]
        os.environ["ANDROID_SERIAL"] = ADB_SERIAL
        print(f"⚠ Multiple devices: {', '.join(serials)}")
        print(f"  Auto-selected: {ADB_SERIAL}")
    else:
        ADB_SERIAL = serials[0]
        os.environ["ANDROID_SERIAL"] = ADB_SERIAL
        print(f"✓ Device connected: {ADB_SERIAL}")


# ═══════════════════════════════════════════════════════════════════════════
#  DEVICE SETUP
# ═══════════════════════════════════════════════════════════════════════════

def setup_device():
    """Push binary, library, and models to the device."""
    dev_dir = PIXEL["device_dir"]
    binary = PIXEL["binary_name"]
    lib_path = PROJECT_ROOT / PIXEL["lib_path"]
    binary_rel = PIXEL.get("binary_path", str(Path("Ndk_test") / binary))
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
        print("    Compile the Android runner first (see validation/device_runner/build_android_runner.sh)")
        sys.exit(1)
    _push_if_needed(binary_path, f"{dev_dir}/{binary}", binary, executable=True, always_push=True)

    # Push ONNX Runtime library
    if not lib_path.exists():
        print(f"  ✗ Library not found: {lib_path}")
        sys.exit(1)
    _push_if_needed(lib_path, f"{dev_dir}/libonnxruntime.so", "libonnxruntime.so")

    # Push C++ standard library (required by the binary)
    print(f"  Pushing libc++_shared.so...", end="", flush=True)
    ndk_cpp_lib = None
    try:
        clang_path = subprocess.run(
            ["which", "aarch64-linux-android31-clang++"],
            capture_output=True, text=True, timeout=5
        )
        if clang_path.returncode == 0:
            ndk_root = Path(clang_path.stdout.strip()).parent.parent
            ndk_cpp_lib = ndk_root / "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
    except Exception:
        pass

    if ndk_cpp_lib and ndk_cpp_lib.exists():
        remote_cpp = f"{dev_dir}/libc++_shared.so"
        remote_size = _remote_size(remote_cpp)
        local_size = ndk_cpp_lib.stat().st_size
        if remote_size == local_size:
            print(" already present, skipping push ✓")
        else:
            adb(f'push "{ndk_cpp_lib}" {remote_cpp}')
            print(" ✓")
    else:
        print(" ⚠ (not found in NDK, may already be on device)")

    # Collect all models we need
    all_models = set()
    for mpath in CFG["repeatability_workloads"].values():
        if mpath.exists():
            all_models.add(mpath)
    for key in ("sensitivity_conv_input", "sensitivity_conv_channel", "sensitivity_fc"):
        for mpath in CFG[key]:
            if mpath.exists():
                all_models.add(mpath)

    pushed = 0
    skipped = 0
    for mpath in all_models:
        remote_model = f"{dev_dir}/models/{mpath.name}"
        remote_size = _remote_size(remote_model)
        local_size = mpath.stat().st_size
        if remote_size == local_size:
            skipped += 1
            continue
        adb(f'push "{mpath}" {remote_model}')
        pushed += 1
    print(f"  Models ready: pushed {pushed}, skipped {skipped} ✓")
    print(f"  Device dir: {dev_dir}")


# ═══════════════════════════════════════════════════════════════════════════
#  BATTERY SYSFS POLLING
# ═══════════════════════════════════════════════════════════════════════════

SYSFS_CHARGE   = "/sys/class/power_supply/battery/charge_counter"
SYSFS_VOLTAGE  = "/sys/class/power_supply/battery/voltage_now"
SYSFS_CURRENT  = "/sys/class/power_supply/battery/current_now"


class BatteryPoller:
    """Polls battery sysfs on the device via a persistent ADB shell session.

    Reads /proc/uptime (CLOCK_BOOTTIME-aligned), charge_counter (μAh),
    voltage_now (μV), and current_now (μA) at ~2.5 Hz using shell builtins
    (read) for minimal overhead (sleep 0.1s + read latency ≈ 0.4s/sample).
    """

    def __init__(self, poll_interval_s: float = 0.1):
        self._interval = poll_interval_s
        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lines: List[str] = []
        self._lock = threading.Lock()

    def start(self):
        """Launch device-side polling loop."""
        # Use 'read' builtins instead of 'cat' to avoid fork overhead.
        # /proc/uptime first field = seconds since boot (CLOCK_BOOTTIME).
        cmd = (
            'adb shell "'
            'while true; do '
            'read t _ < /proc/uptime; '
            f'read c < {SYSFS_CHARGE}; '
            f'read v < {SYSFS_VOLTAGE}; '
            f'read i < {SYSFS_CURRENT}; '
            'echo \\$t \\$c \\$v \\$i; '
            f'sleep {self._interval}; '
            'done"'
        )
        self._lines = []
        self._proc = subprocess.Popen(
            cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        # Background thread to drain stdout (prevents pipe buffer filling)
        self._reader_thread = threading.Thread(
            target=self._read_output, daemon=True
        )
        self._reader_thread.start()
        # Give it a moment to produce the first sample
        time.sleep(0.5)

    def _read_output(self):
        """Continuously read lines from the polling process."""
        try:
            for line in self._proc.stdout:
                stripped = line.strip()
                if stripped:
                    with self._lock:
                        self._lines.append(stripped)
        except (ValueError, OSError):
            pass  # pipe closed

    def stop(self) -> pd.DataFrame:
        """Stop polling and return parsed DataFrame."""
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

        if self._reader_thread:
            self._reader_thread.join(timeout=5)

        with self._lock:
            lines = list(self._lines)

        rows = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 4:
                try:
                    rows.append({
                        "time_boot_ms": float(parts[0]) * 1000,
                        "charge_uah": int(parts[1]),
                        "voltage_uv": int(parts[2]),
                        "current_ua": int(parts[3]),
                    })
                except (ValueError, IndexError):
                    continue

        df = pd.DataFrame(rows)
        if not df.empty:
            dt = (df["time_boot_ms"].max() - df["time_boot_ms"].min()) / 1000
            print(f"  ✓ Battery polling: {len(df)} samples over {dt:.1f}s "
                  f"({len(df)/dt:.1f} Hz)")
        else:
            print("  ⚠ Battery polling: no samples collected")
        return df


def verify_sysfs_access():
    """Check that battery sysfs files are readable without root."""
    print("\n── Checking battery sysfs access ─────────────────────")
    try:
        out = adb_shell(
            f"cat {SYSFS_CHARGE} {SYSFS_VOLTAGE} {SYSFS_CURRENT}",
            check=True,
        )
        vals = out.strip().split()
        if len(vals) >= 3:
            charge = int(vals[0])
            voltage = int(vals[1])
            current = int(vals[2])
            print(f"  charge_counter: {charge} μAh ({charge/1000:.1f} mAh)")
            print(f"  voltage_now:    {voltage} μV ({voltage/1e6:.3f} V)")
            print(f"  current_now:    {current} μA ({current/1000:.1f} mA)")
            return True
    except Exception as e:
        print(f"  ✗ Cannot read battery sysfs: {e}")
        print("    This device may require root for sysfs access.")
        return False


# ═══════════════════════════════════════════════════════════════════════════
#  ENERGY COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════

def compute_energy_from_polling(
    poll_df: pd.DataFrame,
    start_ms: float,
    end_ms: float,
) -> Dict:
    """Compute energy for a time window from battery sysfs polling data.

    Primary method: V×I trapezoidal integration
    Secondary method: charge_counter Coulomb delta × average voltage

    Parameters
    ----------
    poll_df : DataFrame with time_boot_ms, charge_uah, voltage_uv, current_ua
    start_ms : measurement window start (CLOCK_BOOTTIME ms)
    end_ms : measurement window end (CLOCK_BOOTTIME ms)

    Returns
    -------
    dict with energy_j, power_w, n_samples, and supplementary fields
    """
    if poll_df.empty:
        return {"energy_j": 0, "power_w": 0, "n_samples": 0,
                "method": "no_data"}

    df = poll_df.sort_values("time_boot_ms").reset_index(drop=True)

    print(f"    ⏱ Window: {start_ms:.0f} – {end_ms:.0f} ms (boot-relative)")
    print(f"    📊 Poll data range: {df['time_boot_ms'].min():.0f} – "
          f"{df['time_boot_ms'].max():.0f} ms")

    # ── Select samples for the measurement window ─────────────────────
    # Include one sample before start and one after end for bracketing
    before = df[df["time_boot_ms"] <= start_ms]
    after = df[df["time_boot_ms"] >= end_ms]

    if before.empty or after.empty:
        # Fallback: use whatever overlaps within ±2s padding
        window = df[
            (df["time_boot_ms"] >= start_ms - 2000) &
            (df["time_boot_ms"] <= end_ms + 2000)
        ].copy()
    else:
        i_start = before.index[-1]
        i_end = after.index[0]
        window = df.iloc[i_start:i_end + 1].copy()

    if len(window) < 2:
        print(f"    ⚠ Only {len(window)} sample(s) in window — insufficient")
        return {"energy_j": 0, "power_w": 0, "n_samples": len(window),
                "method": "insufficient_data"}

    # ── Method 1: V×I trapezoidal integration ─────────────────────────
    # current_now is negative during discharge, so |I| gives discharge current.
    window["power_w"] = (
        window["current_ua"].abs() * window["voltage_uv"]
    ) / 1e12  # μA × μV / 1e12 = W

    times_s = window["time_boot_ms"].values / 1000.0
    powers_w = window["power_w"].values

    # Clip integration to the exact measurement window via interpolation
    t_start_s = start_ms / 1000.0
    t_end_s = end_ms / 1000.0

    # Insert interpolated points at window boundaries if needed
    if times_s[0] < t_start_s:
        p_interp = np.interp(t_start_s, times_s, powers_w)
        times_s = np.insert(times_s, 0, t_start_s)
        powers_w = np.insert(powers_w, 0, p_interp)
        # Remove samples before start
        mask = times_s >= t_start_s
        times_s = times_s[mask]
        powers_w = powers_w[mask]

    if times_s[-1] > t_end_s:
        p_interp = np.interp(t_end_s, times_s, powers_w)
        times_s = np.append(times_s, t_end_s)
        powers_w = np.append(powers_w, p_interp)
        # Remove samples after end
        mask = times_s <= t_end_s
        times_s = times_s[mask]
        powers_w = powers_w[mask]

    energy_vi_j = float(np.trapezoid(powers_w, times_s))
    duration_s = t_end_s - t_start_s
    avg_power_w = energy_vi_j / duration_s if duration_s > 0 else 0

    # ── Method 2: charge_counter Coulomb delta ────────────────────────
    charge_start = window.iloc[0]["charge_uah"]
    charge_end = window.iloc[-1]["charge_uah"]
    charge_delta_uah = charge_start - charge_end  # positive = consumed
    avg_voltage_v = window["voltage_uv"].mean() / 1e6
    # E(J) = Q(C) × V(V) = (μAh × 3.6e-3 C/μAh) × V
    energy_cc_j = charge_delta_uah * 3.6e-3 * avg_voltage_v

    # ── Report ────────────────────────────────────────────────────────
    n_in_window = len(window)
    print(f"      V×I integration: {n_in_window} samples, "
          f"E={energy_vi_j:.4f} J, P_avg={avg_power_w:.2f} W")
    print(f"      Charge counter:  Δ={charge_delta_uah} μAh, "
          f"V_avg={avg_voltage_v:.3f} V, E={energy_cc_j:.4f} J")
    if charge_delta_uah == 0:
        print(f"      (charge_counter too coarse for this window)")

    return {
        "energy_j": energy_vi_j,
        "energy_cc_j": energy_cc_j,
        "power_w": avg_power_w,
        "avg_voltage_v": avg_voltage_v,
        "charge_delta_uah": int(charge_delta_uah),
        "n_samples": n_in_window,
        "method": "vi_integration",
    }


# ═══════════════════════════════════════════════════════════════════════════
#  BATTERYSTATS DUMP
# ═══════════════════════════════════════════════════════════════════════════

def reset_batterystats():
    """Reset batterystats counters for clean per-rep measurement."""
    adb_shell("dumpsys batterystats --reset", check=False)


def dump_batterystats(label: str = "dump") -> Dict:
    """Dump batterystats and parse key metrics.

    Returns dict with discharge_mah, estimated_cpu_mah, etc.
    """
    out = adb_shell("dumpsys batterystats --charged", check=False)

    result: Dict = {"raw_length": len(out)}

    # Save raw dump for reference
    dump_dir = OUTPUT_DIR / "batterystats_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    dump_file = dump_dir / f"{label}.txt"
    dump_file.write_text(out)
    result["dump_file"] = str(dump_file)

    # Parse total discharge
    m = re.search(r"Discharge:\s*(\d+)\s*mAh", out)
    if m:
        result["discharge_mah"] = int(m.group(1))

    # Parse time on battery
    m = re.search(r"Time on battery:.*?(\d+)h\s*(\d+)m\s*(\d+)s", out)
    if m:
        result["battery_time_s"] = (
            int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        )
    else:
        m = re.search(r"Time on battery:.*?(\d+)m\s*(\d+)s", out)
        if m:
            result["battery_time_s"] = int(m.group(1)) * 60 + int(m.group(2))
        else:
            m = re.search(r"Time on battery:.*?(\d+)s", out)
            if m:
                result["battery_time_s"] = int(m.group(1))

    # Parse global CPU energy
    m = re.search(r"cpu:\s*([0-9.]+)\s*apps:\s*([0-9.]+)", out)
    if m:
        result["cpu_global_mah"] = float(m.group(1))
        result["cpu_apps_mah"] = float(m.group(2))

    # Parse UID 2000 (shell) energy — our binary runs as shell
    m = re.search(r"UID 2000:.*?cpu=([0-9.]+)", out)
    if m:
        result["uid_shell_cpu_mah"] = float(m.group(1))

    return result


# ═══════════════════════════════════════════════════════════════════════════
#  PARSE C++ OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def parse_model_params(filename: str) -> Dict:
    """Extract dimensions / features from model filename."""
    p: Dict = {
        "op": None, "w": None, "h": None,
        "cin": None, "cout": None,
        "inFeat": None, "outFeat": None,
    }
    m = re.match(r"^([a-zA-Z]+)_", filename)
    if m:
        p["op"] = m.group(1)
    for key, pat in [
        ("w", r"w(\d+)"), ("h", r"h(\d+)"),
        ("cin", r"cin(\d+)"), ("cout", r"cout(\d+)"),
        ("inFeat", r"inFeat(\d+)"), ("outFeat", r"outFeat(\d+)"),
    ]:
        m2 = re.search(pat, filename)
        if m2:
            p[key] = int(m2.group(1))
    return p


def compute_mac_count(params: Dict) -> int:
    """Estimate MAC count from parsed model parameters."""
    op = (params.get("op") or "").lower()
    if op in ("conv", "tconv"):
        w = params.get("w") or 1
        h = params.get("h") or 1
        cin = params.get("cin") or 1
        cout = params.get("cout") or 1
        k = 3
        return w * h * k * k * cin * cout
    elif op in ("fc", "linear"):
        inf = params.get("inFeat") or params.get("cin") or 1
        outf = params.get("outFeat") or params.get("cout") or 1
        return inf * outf
    else:
        w = params.get("w") or 1
        h = params.get("h") or 1
        c = params.get("cin") or 1
        return w * h * c


def parse_cpp_output(stdout: str) -> Optional[Dict]:
    """Parse the C++ benchmark binary's stdout.

    Returns dict with:
      runtime_s, num_inferences, usperinf, throughput,
      meas_start_boot_ms, meas_end_boot_ms
    """
    result: Dict = {}

    m = re.search(r"Total execution time:\s*(\d+)", stdout)
    if m:
        result["runtime_s"] = int(m.group(1))

    m = re.search(r"Benchmark inferences:\s*(\d+)", stdout)
    if m:
        result["num_inferences"] = int(m.group(1))

    m = re.search(r"Average per inference:\s*([0-9.]+)", stdout)
    if m:
        result["usperinf"] = float(m.group(1)) * 1e6  # sec → μs

    m = re.search(r"Throughput:\s*([0-9.]+)", stdout)
    if m:
        result["throughput"] = float(m.group(1))

    # CLOCK_BOOTTIME timestamps for measurement phase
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
#  BENCHMARK ONE MODEL
# ═══════════════════════════════════════════════════════════════════════════

def benchmark_single(model_name: str, provider: str) -> Optional[Dict]:
    """Run one model on the device and return parsed metrics.

    Returns: dict with runtime_s, num_inferences, usperinf,
             meas_start_boot_ms, meas_end_boot_ms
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

    stdout = adb_shell(cmd, check=False)

    result = parse_cpp_output(stdout)
    if result is None:
        print(f"\n    ✗ C++ binary output:\n{stdout[:500]}")
        return None

    return result


# ═══════════════════════════════════════════════════════════════════════════
#  REPEATABILITY
# ═══════════════════════════════════════════════════════════════════════════

def run_repeatability(provider: str, reps: int):
    """Run workloads × reps with battery sysfs polling for energy."""
    rows = []
    cooldown = CFG["cooldown_s"]

    for idx, (wclass, mpath) in enumerate(CFG["repeatability_workloads"].items()):
        if not mpath.exists():
            print(f"  ⚠  {mpath.name} not found locally, skipping")
            continue
        model_name = mpath.name

        if idx > 0:
            print(f"\n  ── Cooling {cooldown}s between workload classes ──")
            time.sleep(cooldown)

        print(f"\n{'='*60}")
        print(f"  Repeatability — {wclass} — {provider}  [batterystats]")
        print(f"  Model: {model_name}  |  Reps: {reps}")
        print(f"{'='*60}")

        for r in range(1, reps + 1):
            print(f"\n  Rep {r}/{reps}")

            # Reset batterystats for clean dump
            reset_batterystats()

            # Start battery polling
            poller = BatteryPoller(poll_interval_s=0.1)
            poller.start()

            # Run benchmark
            print(f"    Running {model_name}...", end="", flush=True)
            res = benchmark_single(model_name, provider)
            if res is None:
                print(" FAILED")
                poller.stop()
                continue
            print(f" usperinf={res['usperinf']:.1f}")

            # Stop polling and get data
            poll_df = poller.stop()

            # Dump batterystats
            bs = dump_batterystats(
                f"rep_{wclass}_{provider}_{r}"
            )
            bs_discharge = bs.get("discharge_mah", 0)
            bs_shell_cpu = bs.get("uid_shell_cpu_mah", 0)
            print(f"    Batterystats: discharge={bs_discharge}mAh, "
                  f"shell_cpu={bs_shell_cpu:.4f}mAh")

            # Compute energy from polling data
            meas_start = res.get("meas_start_boot_ms", 0)
            meas_end = res.get("meas_end_boot_ms", 0)

            if not poll_df.empty and meas_start and meas_end:
                energy = compute_energy_from_polling(
                    poll_df, meas_start, meas_end
                )
            else:
                energy = {"energy_j": 0, "power_w": 0, "n_samples": 0,
                          "method": "no_data"}

            n_inf = res["num_inferences"]
            energy_j = energy["energy_j"]
            mjperinf = (energy_j / n_inf) * 1000 if n_inf > 0 else 0

            print(f"    E={energy_j:.4f}J  power={energy['power_w']:.2f}W  "
                  f"mJ/inf={mjperinf:.3f}")

            # Save polling data for debugging
            if not poll_df.empty:
                poll_dir = OUTPUT_DIR / "polling_data"
                poll_dir.mkdir(parents=True, exist_ok=True)
                poll_df.to_csv(
                    poll_dir / f"rep_{wclass}_{provider}_{r}_poll.csv",
                    index=False,
                )

            rows.append({
                "platform": "pixel_batterystats",
                "provider": provider,
                "model": model_name,
                "workload_class": wclass,
                "rep": r,
                "runtime_s": res.get("runtime_s", 0),
                "energy_j": energy_j,
                "usperinf": res["usperinf"],
                "mjperinf": mjperinf,
                "num_inferences": n_inf,
                "power_w": energy.get("power_w", 0),
                "meas_start_boot_ms": meas_start,
                "meas_end_boot_ms": meas_end,
                "n_poll_samples": energy.get("n_samples", 0),
                "charge_delta_uah": energy.get("charge_delta_uah", 0),
                "avg_voltage_v": energy.get("avg_voltage_v", 0),
                "energy_cc_j": energy.get("energy_cc_j", 0),
                "bs_discharge_mah": bs_discharge,
                "bs_shell_cpu_mah": bs_shell_cpu,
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

def run_sensitivity(provider: str, reps: int):
    """Run scaling tests with battery sysfs polling for energy."""
    rows = []
    cooldown = CFG["cooldown_s"]

    tests = {
        "conv_input":   CFG["sensitivity_conv_input"],
        "conv_channel": CFG["sensitivity_conv_channel"],
        "fc_params":    CFG["sensitivity_fc"],
    }

    for tidx, (tname, models) in enumerate(tests.items()):
        if not models:
            print(f"  ⚠  No models for {tname}, skipping")
            continue

        if tidx > 0:
            print(f"\n  ── Cooling {cooldown}s between test types ──")
            time.sleep(cooldown)

        print(f"\n{'='*60}")
        print(f"  Sensitivity — {tname} — {provider}  [batterystats]")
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

                # Reset batterystats
                reset_batterystats()

                # Start polling
                poller = BatteryPoller(poll_interval_s=0.1)
                poller.start()

                # Run benchmark
                print(f"    Running...", end="", flush=True)
                res = benchmark_single(model_name, provider)
                if res is None:
                    print(" FAILED")
                    poller.stop()
                    continue
                print(f" usperinf={res['usperinf']:.1f}")

                # Stop polling
                poll_df = poller.stop()

                # Dump batterystats
                bs = dump_batterystats(
                    f"sens_{tname}_{model_name}_{provider}_r{r}"
                )

                # Compute energy
                meas_start = res.get("meas_start_boot_ms", 0)
                meas_end = res.get("meas_end_boot_ms", 0)

                if not poll_df.empty and meas_start and meas_end:
                    energy = compute_energy_from_polling(
                        poll_df, meas_start, meas_end
                    )
                else:
                    energy = {"energy_j": 0, "power_w": 0, "n_samples": 0,
                              "method": "no_data"}

                n_inf = res["num_inferences"]
                energy_j = energy["energy_j"]
                mjperinf = (energy_j / n_inf) * 1000 if n_inf > 0 else 0

                print(f"    E={energy_j:.4f}J  mJ/inf={mjperinf:.3f}")

                # Save polling data
                if not poll_df.empty:
                    poll_dir = OUTPUT_DIR / "polling_data"
                    poll_dir.mkdir(parents=True, exist_ok=True)
                    poll_df.to_csv(
                        poll_dir / f"sens_{tname}_{model_name}_{provider}_r{r}_poll.csv",
                        index=False,
                    )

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
                    "platform": "pixel_batterystats",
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
                    "power_w": energy.get("power_w", 0),
                    "n_poll_samples": energy.get("n_samples", 0),
                    "charge_delta_uah": energy.get("charge_delta_uah", 0),
                    "avg_voltage_v": energy.get("avg_voltage_v", 0),
                    "energy_cc_j": energy.get("energy_cc_j", 0),
                })

                if r < reps:
                    print(f"    Cooling for {cooldown}s...", end="", flush=True)
                    time.sleep(cooldown)
                    print(" ready")

            # Cool down between models
            if midx < len(models) - 1:
                print(f"    ── Cooling {cooldown}s between models ──")
                time.sleep(cooldown)

    df = pd.DataFrame(rows)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global CFG, PIXEL, OUTPUT_DIR

    parser = argparse.ArgumentParser(
        description="Batterystats validation (Pixel): repeatability & sensitivity",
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
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Directory for output CSVs, dumps, polling data, and manifest",
    )
    args = parser.parse_args()

    # Load config
    if not args.config.exists():
        print(f"✗ Config not found: {args.config}")
        sys.exit(1)
    CFG = load_config(args.config)
    PIXEL = CFG["pixel"]
    print(f"✓ Config loaded: {args.config.name}")
    print(f"  Timing: {CFG['warmup_s']}s warmup + {CFG['silence_s']}s silence "
          f"+ {CFG['measurement_s']}s measurement + {CFG['cooldown_s']}s cooldown")
    print(f"  Energy method: battery sysfs V×I integration (~2.5 Hz)")
    OUTPUT_DIR = args.output_dir.resolve()
    print(f"  Output dir: {OUTPUT_DIR}")

    # Handle provider(s)
    if args.provider:
        providers = args.provider if isinstance(args.provider, list) else [args.provider]
    else:
        providers = [PIXEL.get("provider", "cpu")]
    print(f"  Provider(s): {', '.join(providers)}")

    # Check device
    check_device()

    # Verify sysfs access
    if not verify_sysfs_access():
        print("\n✗ Cannot read battery sysfs — batterystats method unavailable")
        sys.exit(1)

    # Setup device (push binary + models)
    setup_device()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode in ("repeatability", "all"):
        reps = args.reps or CFG["reps_repeatability"]
        all_dfs = []
        for provider in providers:
            df = run_repeatability(provider, reps=reps)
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
                    "energy_method": "battery_sysfs_vi_integration",
                },
            )
            print(f"✓ Run manifest → {manifest}")

    if args.mode in ("sensitivity", "all"):
        reps = args.reps or CFG["reps_sensitivity"]
        all_dfs = []
        for provider in providers:
            df = run_sensitivity(provider, reps=reps)
            all_dfs.append(df)
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            out_csv = OUTPUT_DIR / "sensitivity_results.csv"
            combined.to_csv(out_csv, index=False)
            print(f"\n✓ Sensitivity results → {out_csv}")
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
                    "reps": reps,
                    "energy_method": "battery_sysfs_vi_integration",
                },
            )
            print(f"✓ Run manifest → {manifest}")

    print("\n" + "=" * 60)
    print("  Done.  Run  python analyze_validation.py  for metrics & plots.")
    print("=" * 60)


if __name__ == "__main__":
    main()
