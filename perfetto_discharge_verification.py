#!/usr/bin/env python3
"""
Long-run Perfetto discharge verification
=======================================

Run a single model for a long continuous measurement window and compare:

1. Perfetto battery charge counters -> consumed mAh
2. Perfetto rail-energy estimates -> converted mAh
3. Device-side battery snapshots -> cross-path consistency check

This script does not use the `dumpsys batterystats` pipeline. The before/after
device reads here come only from battery sysfs plus `dumpsys battery`.

The main in-trace comparison is therefore:
    "How do selected rail sums compare with Perfetto battery discharge?"

The start/end sysfs snapshots are retained as a consistency check, not as the
primary comparison target in the summary plot.

Example:
    python3 perfetto_discharge_verification.py --provider cpu --workload heavy --measurement-s 3600
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

import perfetto_validation as pv
from validation_metadata import write_run_manifest


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "perfetto_discharge_runs"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_sysfs_int(path: str) -> Optional[int]:
    out = pv.adb_shell(f"cat {path} 2>/dev/null || echo NA", check=False).strip()
    return int(out) if re.fullmatch(r"-?\d+", out or "") else None


def _read_sysfs_text(path: str) -> Optional[str]:
    out = pv.adb_shell(f"cat {path} 2>/dev/null || echo NA", check=False).strip()
    return out if out and out != "NA" else None


def read_device_battery_snapshot_sysfs() -> Dict[str, object]:
    """Read a lightweight device battery snapshot from sysfs and dumpsys battery.

    This is only for start/end consistency checks in the Perfetto workflow.
    It is intentionally separate from the batterystats-based measurement path.
    """
    snapshot = {
        "device_capacity_pct": _read_sysfs_int("/sys/class/power_supply/battery/capacity"),
        "device_charge_uah": _read_sysfs_int("/sys/class/power_supply/battery/charge_counter"),
        "device_voltage_uv": _read_sysfs_int("/sys/class/power_supply/battery/voltage_now"),
        "device_current_ua": _read_sysfs_int("/sys/class/power_supply/battery/current_now"),
        "device_status": _read_sysfs_text("/sys/class/power_supply/battery/status"),
        "captured_at_epoch_s": time.time(),
    }

    dumpsys = pv.adb_shell("dumpsys battery", check=False)
    level_match = re.search(r"level:\s*(\d+)", dumpsys)
    scale_match = re.search(r"scale:\s*(\d+)", dumpsys)
    if level_match and scale_match and int(scale_match.group(1)) > 0:
        snapshot["dumpsys_level"] = int(level_match.group(1))
        snapshot["dumpsys_scale"] = int(scale_match.group(1))
        snapshot["dumpsys_capacity_pct"] = (
            int(level_match.group(1)) / int(scale_match.group(1)) * 100.0
        )
    else:
        snapshot["dumpsys_level"] = np.nan
        snapshot["dumpsys_scale"] = np.nan
        snapshot["dumpsys_capacity_pct"] = np.nan
    return snapshot


def choose_model(cfg: Dict, *, workload: str, model_override: Optional[str]) -> Path:
    """Resolve the local model path for the long-run benchmark."""
    if model_override:
        candidate = Path(model_override).expanduser()
        if candidate.exists():
            return candidate.resolve()
        for base in [SCRIPT_DIR / "models", SCRIPT_DIR]:
            matches = list(base.rglob(model_override))
            if matches:
                return matches[0].resolve()
        raise FileNotFoundError(f"Model not found: {model_override}")

    try:
        return Path(cfg["repeatability_workloads"][workload]).resolve()
    except KeyError as exc:
        raise ValueError(f"Unknown workload class: {workload}") from exc


def override_timings(cfg: Dict, args: argparse.Namespace) -> Dict:
    """Clone the shared config and apply CLI timing overrides."""
    updated = dict(cfg)
    updated["warmup_s"] = args.warmup_s if args.warmup_s is not None else cfg["warmup_s"]
    updated["silence_s"] = args.silence_s if args.silence_s is not None else cfg["silence_s"]
    updated["measurement_s"] = args.measurement_s if args.measurement_s is not None else cfg["measurement_s"]
    updated["cooldown_s"] = args.cooldown_s if args.cooldown_s is not None else cfg["cooldown_s"]
    return updated


def compute_expected_drop_pct(discharge_mah: float, capacity_mah: float) -> float:
    if capacity_mah <= 0 or np.isnan(discharge_mah):
        return np.nan
    return discharge_mah / capacity_mah * 100.0


def ensure_model_on_device(model_path: Path) -> None:
    """Push the chosen model if it is not already present on the device."""
    remote_path = f"{pv.PIXEL['device_dir']}/models/{model_path.name}"
    exists = pv.adb_shell(f"test -f {remote_path} && echo 1 || echo 0", check=False).strip() == "1"
    if exists:
        return
    print(f"Pushing chosen model to device: {model_path.name}")
    pv.adb(f'push "{model_path}" {remote_path}')


def main():
    parser = argparse.ArgumentParser(
        description="Run a long Perfetto battery-discharge verification on the Pixel.",
    )
    parser.add_argument(
        "--provider",
        choices=["cpu", "nnapi"],
        default=None,
        help="Execution provider. Defaults to the provider in validation_config.yaml.",
    )
    parser.add_argument(
        "--workload",
        choices=["small", "medium", "heavy"],
        default="heavy",
        help="Repeatability workload to use when --model is not provided.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit model file to run. Overrides --workload.",
    )
    parser.add_argument(
        "--measurement-s",
        type=int,
        default=3600,
        help="Continuous benchmark duration in seconds (default: 3600 = 1 hour).",
    )
    parser.add_argument(
        "--warmup-s",
        type=int,
        default=10,
        help="Warmup duration in seconds before the long measurement.",
    )
    parser.add_argument(
        "--silence-s",
        type=int,
        default=0,
        help="Optional silence duration before measurement.",
    )
    parser.add_argument(
        "--cooldown-s",
        type=int,
        default=0,
        help="Cooldown value stored in the config snapshot for completeness.",
    )
    parser.add_argument(
        "--perfetto-buffer-s",
        type=int,
        default=45,
        help="Extra seconds added to the Perfetto trace duration for startup/flush margin.",
    )
    parser.add_argument(
        "--post-settle-s",
        type=int,
        default=10,
        help="Seconds to wait after the benchmark before the final battery snapshot.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to validation_config.yaml",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for timestamped output runs.",
    )
    args = parser.parse_args()

    if args.measurement_s <= 0:
        raise ValueError("--measurement-s must be > 0")

    cfg = pv.load_config(args.config)
    cfg = override_timings(cfg, args)
    capacity_mah = float(cfg["pixel"].get("battery_capacity_mah", 0) or 0)
    if capacity_mah <= 0:
        raise ValueError(
            "pixel.battery_capacity_mah must be set in validation_config.yaml for discharge verification."
        )

    provider = args.provider or cfg["pixel"].get("provider", "cpu")
    model_path = choose_model(cfg, workload=args.workload, model_override=args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found locally: {model_path}")

    run_id = f"perfetto_discharge_{_timestamp()}_{provider}"
    output_dir = args.output_root.resolve() / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse the validated Perfetto pipeline.
    pv.CFG = cfg
    pv.PIXEL = cfg["pixel"]
    pv.OUTPUT_DIR = output_dir

    print(f"Run ID: {run_id}")
    print(f"Provider: {provider}")
    print(f"Model: {model_path.name}")
    print(
        f"Timing: {cfg['warmup_s']}s warmup + {cfg['silence_s']}s silence + "
        f"{cfg['measurement_s']}s measurement"
    )
    print(f"Battery capacity: {capacity_mah:.1f} mAh")
    print(f"Output dir: {output_dir}")

    pv.check_device()
    pv.setup_device()
    ensure_model_on_device(model_path)

    pre = read_device_battery_snapshot_sysfs()
    print(
        "Pre-run battery: "
        f"{pre.get('device_capacity_pct')}% sysfs, "
        f"{pre.get('device_charge_uah')} μAh, "
        f"status={pre.get('device_status')}"
    )

    total_run_s = cfg["warmup_s"] + cfg["silence_s"] + cfg["measurement_s"]
    perfetto_duration_ms = (total_run_s + args.perfetto_buffer_s) * 1000
    trace_name = f"discharge_{provider}_{model_path.stem}.perfetto-trace"

    pv.start_perfetto(perfetto_duration_ms)
    try:
        print(f"Running long benchmark for {cfg['measurement_s']} seconds...", flush=True)
        result = pv.benchmark_single(model_path.name, provider)
        if result is None:
            raise RuntimeError("Benchmark execution failed; no valid output parsed.")
    finally:
        pv.stop_perfetto()

    trace_path = pv.pull_trace(trace_name)

    if args.post_settle_s > 0:
        print(f"Waiting {args.post_settle_s}s before the post-run battery snapshot...")
        time.sleep(args.post_settle_s)

    post = read_device_battery_snapshot_sysfs()
    print(
        "Post-run battery: "
        f"{post.get('device_capacity_pct')}% sysfs, "
        f"{post.get('device_charge_uah')} μAh, "
        f"status={post.get('device_status')}"
    )

    power_df = pv.extract_power_from_trace(trace_path)
    battery_df = pv.extract_battery_counters_from_trace(trace_path)
    rails = pv.PIXEL.get("power_rails", [])

    meas_start_boot = result["meas_start_boot_ms"]
    meas_end_boot = result["meas_end_boot_ms"]
    energy = (
        pv.compute_energy_for_window(power_df, meas_start_boot, meas_end_boot, rails)
        if power_df is not None and not power_df.empty
        else {"power_w": np.nan, "energy_j": np.nan}
    )
    battery = (
        pv.compute_battery_metrics_for_window(battery_df, meas_start_boot, meas_end_boot)
        if battery_df is not None and not battery_df.empty
        else pv.compute_battery_metrics_for_window(pd.DataFrame(), meas_start_boot, meas_end_boot)
    )

    # Device-side snapshots are the validation target here. They are not the
    # batterystats method; they are simple start/end battery reads.
    device_drop_pct = np.nan
    if pre.get("device_capacity_pct") is not None and post.get("device_capacity_pct") is not None:
        device_drop_pct = max(float(pre["device_capacity_pct"]) - float(post["device_capacity_pct"]), 0.0)

    device_charge_delta_uah = np.nan
    device_discharge_mah = np.nan
    if pre.get("device_charge_uah") is not None and post.get("device_charge_uah") is not None:
        device_charge_delta_uah = max(float(pre["device_charge_uah"]) - float(post["device_charge_uah"]), 0.0)
        device_discharge_mah = device_charge_delta_uah / 1000.0

    perfetto_batt_discharge_mah = battery.get("perfetto_batt_discharge_mah", np.nan)
    perfetto_expected_drop_pct = compute_expected_drop_pct(perfetto_batt_discharge_mah, capacity_mah)
    device_expected_drop_pct = compute_expected_drop_pct(device_discharge_mah, capacity_mah)

    rail_discharge_mah = np.nan
    if (
        battery.get("perfetto_batt_avg_voltage_v") is not None
        and not np.isnan(battery.get("perfetto_batt_avg_voltage_v", np.nan))
        and energy.get("energy_j") is not None
        and not np.isnan(energy.get("energy_j", np.nan))
        and battery.get("perfetto_batt_avg_voltage_v", 0) > 0
    ):
        rail_discharge_mah = energy["energy_j"] / (battery["perfetto_batt_avg_voltage_v"] * 3.6)

    duration_s = max((meas_end_boot - meas_start_boot) / 1000.0, 0.0)
    row = {
        "platform": "pixel_perfetto_discharge",
        "provider": provider,
        "model": model_path.name,
        "workload_class": args.workload if args.model is None else np.nan,
        "runtime_s": result.get("runtime_s", np.nan),
        "warmup_s": cfg["warmup_s"],
        "silence_s": cfg["silence_s"],
        "measurement_s": cfg["measurement_s"],
        "measured_window_s": duration_s,
        "num_inferences": result.get("num_inferences", np.nan),
        "usperinf": result.get("usperinf", np.nan),
        "meas_start_boot_ms": meas_start_boot,
        "meas_end_boot_ms": meas_end_boot,
        "trace_path": str(trace_path.resolve()),
        "selected_rail_energy_j": energy.get("energy_j", np.nan),
        "selected_rail_power_w": energy.get("power_w", np.nan),
        "selected_rail_discharge_mah_est": rail_discharge_mah,
        "battery_capacity_mah": capacity_mah,
        **battery,
        "perfetto_expected_drop_pct": perfetto_expected_drop_pct,
        "device_capacity_start_pct": pre.get("device_capacity_pct", np.nan),
        "device_capacity_end_pct": post.get("device_capacity_pct", np.nan),
        "device_capacity_drop_pct": device_drop_pct,
        "device_charge_start_uah": pre.get("device_charge_uah", np.nan),
        "device_charge_end_uah": post.get("device_charge_uah", np.nan),
        "device_charge_delta_uah": device_charge_delta_uah,
        "device_discharge_mah": device_discharge_mah,
        "device_expected_drop_pct": device_expected_drop_pct,
        "device_status_start": pre.get("device_status"),
        "device_status_end": post.get("device_status"),
        "dumpsys_capacity_start_pct": pre.get("dumpsys_capacity_pct", np.nan),
        "dumpsys_capacity_end_pct": post.get("dumpsys_capacity_pct", np.nan),
        "perfetto_vs_device_drop_error_pct_points": (
            device_drop_pct - perfetto_expected_drop_pct
            if not np.isnan(device_drop_pct) and not np.isnan(perfetto_expected_drop_pct)
            else np.nan
        ),
        "perfetto_trace_vs_device_pct_error_pct_points": (
            device_drop_pct - battery.get("perfetto_batt_capacity_drop_pct", np.nan)
            if not np.isnan(device_drop_pct) and not np.isnan(battery.get("perfetto_batt_capacity_drop_pct", np.nan))
            else np.nan
        ),
    }

    df = pd.DataFrame([row])
    out_csv = output_dir / "discharge_verification_results.csv"
    df.to_csv(out_csv, index=False)

    manifest = write_run_manifest(
        output_dir,
        script_name=Path(__file__).name,
        mode="discharge_verification",
        providers=[provider],
        config_path=args.config,
        config=cfg,
        extra={
            "adb_serial": pv.ADB_SERIAL,
            "device_dir": pv.PIXEL.get("device_dir"),
            "trace_path": str(trace_path.resolve()),
            "results_csv": str(out_csv.resolve()),
            "model": str(model_path.resolve()),
            "measurement_s": cfg["measurement_s"],
            "warmup_s": cfg["warmup_s"],
            "silence_s": cfg["silence_s"],
            "perfetto_buffer_s": args.perfetto_buffer_s,
            "post_settle_s": args.post_settle_s,
        },
    )

    print("\n" + "=" * 72)
    print("  PERFETTO DISCHARGE VERIFICATION")
    print("=" * 72)
    print(f"  Model: {model_path.name}")
    print(f"  Provider: {provider}")
    print(f"  Measurement window: {duration_s:.1f}s")
    print(f"  Device battery drop: {device_drop_pct:.3f}%")
    print(f"  Perfetto battery discharge: {perfetto_batt_discharge_mah:.3f} mAh")
    print(f"  Expected drop from Perfetto mAh: {perfetto_expected_drop_pct:.3f}%")
    print(f"  Perfetto trace battery-percent drop: {battery.get('perfetto_batt_capacity_drop_pct', np.nan):.3f}%")
    print(f"  Selected-rail energy: {energy.get('energy_j', np.nan):.4f} J")
    print(f"  Selected-rail mAh estimate: {rail_discharge_mah:.3f} mAh")
    print(
        "  Error (device drop - expected Perfetto drop): "
        f"{row['perfetto_vs_device_drop_error_pct_points']:.3f} percentage points"
    )
    print(f"\nResults CSV -> {out_csv}")
    print(f"Run manifest -> {manifest}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
