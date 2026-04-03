#!/usr/bin/env python3
"""
Discharge verification analysis
===============================

Translate measured battery discharge into the battery percentage drop that
should be visible on the phone:

    battery_drop_pct = discharge_mah / battery_capacity_mah * 100

The script supports two workflows:

1. Calculator mode
   Give a measured discharge directly, optionally with a runtime, to estimate
   both the immediate battery drop and the projected drop for a longer run
   such as one hour.

2. Validation-results mode
   Read ``repeatability_results.csv`` or ``sensitivity_results.csv`` from the
   existing batterystats pipeline, derive the best available mAh estimate for
   each run, and write per-run plus grouped summary tables.

Usage examples:
    python analyze_discharge_verification.py
    python analyze_discharge_verification.py --results-csv validation/batterystats_results/repeatability_results.csv
    python analyze_discharge_verification.py --discharge-mah 120 --runtime-h 1 --capacity-mah 4785
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import yaml

try:
    from perfetto_validation import (
        compute_battery_metrics_for_window,
        extract_battery_counters_from_trace,
    )
except Exception:
    compute_battery_metrics_for_window = None
    extract_battery_counters_from_trace = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"
DEFAULT_RESULTS_CSV = SCRIPT_DIR / "batterystats_results" / "repeatability_results.csv"
DEFAULT_DUMPS_DIR = SCRIPT_DIR / "batterystats_results" / "batterystats_dumps"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "tables" / "discharge_verification"
CHARGE_COUNTER_RELIABLE_MAH = 5.0
PERFETTO_BATT_COLUMNS = [
    "perfetto_batt_n_samples",
    "perfetto_batt_charge_delta_uah",
    "perfetto_batt_discharge_mah",
    "perfetto_batt_capacity_start_pct",
    "perfetto_batt_capacity_end_pct",
    "perfetto_batt_capacity_drop_pct",
    "perfetto_batt_avg_voltage_v",
    "perfetto_batt_energy_j",
    "perfetto_batt_vi_energy_j",
    "perfetto_batt_power_w",
]


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(SCRIPT_DIR))
    except ValueError:
        return str(path)


def load_capacity_from_config(config_path: Path) -> Optional[float]:
    if not config_path.exists():
        return None

    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}

    pixel = cfg.get("pixel", {})
    capacity = pixel.get("battery_capacity_mah")
    if capacity is None:
        return None

    try:
        return float(capacity)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid pixel.battery_capacity_mah in {_display_path(config_path)}: {capacity!r}"
        )


def infer_capacity_from_dumps(dumps_dir: Path) -> tuple[Optional[float], str]:
    if not dumps_dir.exists():
        return None, f"dumps directory not found: {_display_path(dumps_dir)}"

    capacities: list[float] = []
    pattern = re.compile(r"Estimated battery capacity:\s*([0-9]+(?:\.[0-9]+)?)\s*mAh")

    for dump_path in sorted(dumps_dir.glob("*.txt")):
        text = dump_path.read_text(errors="ignore")
        match = pattern.search(text)
        if match:
            capacities.append(float(match.group(1)))

    if not capacities:
        return None, f"no battery capacity found in {_display_path(dumps_dir)}"

    rounded = [round(v, 3) for v in capacities]
    most_common, count = Counter(rounded).most_common(1)[0]
    lo = min(capacities)
    hi = max(capacities)
    detail = (
        f"inferred from {len(capacities)} dump(s) in {_display_path(dumps_dir)} "
        f"(mode {most_common:g} mAh, range {lo:g}-{hi:g})"
    )
    return float(most_common), detail


def resolve_capacity(args: argparse.Namespace) -> tuple[float, str]:
    if args.capacity_mah is not None:
        return float(args.capacity_mah), "CLI --capacity-mah"

    config_capacity = load_capacity_from_config(args.config)
    if config_capacity is not None:
        return config_capacity, f"config {_display_path(args.config)}"

    inferred_capacity, detail = infer_capacity_from_dumps(args.dumps_dir)
    if inferred_capacity is not None:
        return inferred_capacity, detail

    raise ValueError(
        "Battery capacity could not be resolved. "
        "Provide --capacity-mah, add pixel.battery_capacity_mah to the config, "
        "or point --dumps-dir to batterystats dumps."
    )


def measurement_window_s(df: pd.DataFrame) -> pd.Series:
    if {"meas_start_boot_ms", "meas_end_boot_ms"}.issubset(df.columns):
        window_s = (df["meas_end_boot_ms"] - df["meas_start_boot_ms"]) / 1000.0
        return window_s.where(window_s > 0)
    return pd.Series(np.nan, index=df.index, dtype=float)


def infer_perfetto_trace_path(row: pd.Series, results_dir: Path) -> Optional[Path]:
    """Infer the raw trace path for one Perfetto CSV row."""
    try:
        provider = str(row["provider"])
        rep = int(row["rep"])
    except (KeyError, TypeError, ValueError):
        return None

    if pd.notna(row.get("workload_class")):
        workload = str(row["workload_class"])
        return results_dir / f"rep_{workload}_{provider}_{rep}.perfetto-trace"

    if pd.notna(row.get("test_type")) and pd.notna(row.get("model")):
        test_type = str(row["test_type"])
        model = str(row["model"])
        return results_dir / f"sens_{test_type}_{model}_{provider}_r{rep}.perfetto-trace"

    return None


def augment_perfetto_rows_from_traces(df: pd.DataFrame, results_csv: Path) -> pd.DataFrame:
    """Backfill Perfetto battery-counter metrics from raw trace files when needed."""
    if extract_battery_counters_from_trace is None or compute_battery_metrics_for_window is None:
        return df
    if "platform" not in df.columns:
        return df

    perfetto_mask = df["platform"].astype(str) == "pixel_perfetto"
    if not perfetto_mask.any():
        return df

    results_dir = results_csv.parent
    augmented: dict[int, dict[str, float]] = {}

    for idx, row in df[perfetto_mask].iterrows():
        has_metrics = (
            "perfetto_batt_charge_delta_uah" in df.columns
            and pd.notna(row.get("perfetto_batt_charge_delta_uah"))
        )
        has_capacity = (
            "perfetto_batt_capacity_drop_pct" in df.columns
            and pd.notna(row.get("perfetto_batt_capacity_drop_pct"))
        )
        if has_metrics and has_capacity:
            continue

        if pd.isna(row.get("meas_start_boot_ms")) or pd.isna(row.get("meas_end_boot_ms")):
            continue

        trace_path = infer_perfetto_trace_path(row, results_dir)
        if trace_path is None or not trace_path.exists():
            continue

        battery_df = extract_battery_counters_from_trace(trace_path, verbose=False)
        if battery_df is None or battery_df.empty:
            continue

        metrics = compute_battery_metrics_for_window(
            battery_df,
            float(row["meas_start_boot_ms"]),
            float(row["meas_end_boot_ms"]),
            verbose=False,
        )
        augmented[idx] = metrics

    if not augmented:
        return df

    metric_df = pd.DataFrame.from_dict(augmented, orient="index")
    out = df.copy()
    for col in PERFETTO_BATT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        if col in metric_df.columns:
            existing = out.loc[metric_df.index, col]
            out.loc[metric_df.index, col] = existing.where(existing.notna(), metric_df[col])

    print(
        f"Augmented {len(metric_df)} Perfetto row(s) with battery counters "
        f"from raw traces in {_display_path(results_dir)}"
    )
    return out


def choose_discharge_measurements(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["discharge_mah_perfetto_batt"] = np.nan
    if "perfetto_batt_charge_delta_uah" in out.columns:
        out["discharge_mah_perfetto_batt"] = out["perfetto_batt_charge_delta_uah"] / 1000.0
    if "perfetto_batt_discharge_mah" in out.columns:
        out["discharge_mah_perfetto_batt"] = out["discharge_mah_perfetto_batt"].fillna(
            out["perfetto_batt_discharge_mah"]
        )

    out["discharge_mah_perfetto_batt_vi"] = np.nan
    if {"perfetto_batt_vi_energy_j", "perfetto_batt_avg_voltage_v"}.issubset(out.columns):
        valid = (
            out["perfetto_batt_vi_energy_j"].notna()
            & out["perfetto_batt_avg_voltage_v"].notna()
            & (out["perfetto_batt_vi_energy_j"] > 0)
            & (out["perfetto_batt_avg_voltage_v"] > 0)
        )
        out.loc[valid, "discharge_mah_perfetto_batt_vi"] = (
            out.loc[valid, "perfetto_batt_vi_energy_j"]
            / (out.loc[valid, "perfetto_batt_avg_voltage_v"] * 3.6)
        )

    out["discharge_mah_charge_counter"] = np.nan
    if "charge_delta_uah" in out.columns:
        out["discharge_mah_charge_counter"] = out["charge_delta_uah"] / 1000.0

    out["discharge_mah_vi"] = np.nan
    if {"energy_j", "avg_voltage_v"}.issubset(out.columns):
        valid = (
            out["energy_j"].notna()
            & out["avg_voltage_v"].notna()
            & (out["energy_j"] > 0)
            & (out["avg_voltage_v"] > 0)
        )
        out.loc[valid, "discharge_mah_vi"] = (
            out.loc[valid, "energy_j"] / (out.loc[valid, "avg_voltage_v"] * 3.6)
        )

    out["discharge_mah_batterystats"] = np.nan
    if "bs_discharge_mah" in out.columns:
        out["discharge_mah_batterystats"] = out["bs_discharge_mah"].astype(float)

    out["measurement_window_s"] = measurement_window_s(out)

    selected = np.full(len(out), np.nan, dtype=float)
    source = np.full(len(out), "unavailable", dtype=object)
    if "runtime_s" in out.columns:
        duration_s = out["runtime_s"].astype(float).copy()
    else:
        duration_s = pd.Series(np.nan, index=out.index, dtype=float)

    perfetto_batt_available = out["discharge_mah_perfetto_batt"].fillna(0) > 0
    perfetto_batt_reliable = out["discharge_mah_perfetto_batt"].fillna(0) >= CHARGE_COUNTER_RELIABLE_MAH
    perfetto_batt_vi_available = out["discharge_mah_perfetto_batt_vi"].fillna(0) > 0
    charge_counter_available = out["discharge_mah_charge_counter"].fillna(0) > 0
    charge_counter_reliable = out["discharge_mah_charge_counter"].fillna(0) >= CHARGE_COUNTER_RELIABLE_MAH
    vi_available = out["discharge_mah_vi"].fillna(0) > 0
    batterystats_available = out["discharge_mah_batterystats"].fillna(0) > 0

    perfetto_charge = perfetto_batt_reliable
    selected[perfetto_charge] = out.loc[perfetto_charge, "discharge_mah_perfetto_batt"]
    source[perfetto_charge] = "perfetto_battery_charge_counter"
    duration_s.loc[perfetto_charge] = (
        out.loc[perfetto_charge, "measurement_window_s"]
        .fillna(out.loc[perfetto_charge, "runtime_s"])
    )

    perfetto_vi_fallback = (~perfetto_charge) & perfetto_batt_vi_available
    selected[perfetto_vi_fallback] = out.loc[perfetto_vi_fallback, "discharge_mah_perfetto_batt_vi"]
    source[perfetto_vi_fallback] = "perfetto_battery_vi_estimate"
    duration_s.loc[perfetto_vi_fallback] = (
        out.loc[perfetto_vi_fallback, "measurement_window_s"]
        .fillna(out.loc[perfetto_vi_fallback, "runtime_s"])
    )

    perfetto_charge_low_res = (~perfetto_charge) & (~perfetto_vi_fallback) & perfetto_batt_available
    selected[perfetto_charge_low_res] = out.loc[perfetto_charge_low_res, "discharge_mah_perfetto_batt"]
    source[perfetto_charge_low_res] = "perfetto_battery_charge_counter_low_resolution"
    duration_s.loc[perfetto_charge_low_res] = (
        out.loc[perfetto_charge_low_res, "measurement_window_s"]
        .fillna(out.loc[perfetto_charge_low_res, "runtime_s"])
    )

    charge_counter = (~perfetto_charge) & (~perfetto_vi_fallback) & (~perfetto_charge_low_res) & charge_counter_reliable
    selected[charge_counter] = out.loc[charge_counter, "discharge_mah_charge_counter"]
    source[charge_counter] = "charge_counter"
    duration_s.loc[charge_counter] = (
        out.loc[charge_counter, "measurement_window_s"]
        .fillna(out.loc[charge_counter, "runtime_s"])
    )

    vi_fallback = (~perfetto_charge) & (~perfetto_vi_fallback) & (~perfetto_charge_low_res) & (~charge_counter) & vi_available
    selected[vi_fallback] = out.loc[vi_fallback, "discharge_mah_vi"]
    source[vi_fallback] = "vi_energy_estimate"
    duration_s.loc[vi_fallback] = (
        out.loc[vi_fallback, "measurement_window_s"]
        .fillna(out.loc[vi_fallback, "runtime_s"])
    )

    batterystats_fallback = (
        (~perfetto_charge)
        & (~perfetto_vi_fallback)
        & (~perfetto_charge_low_res)
        & (~charge_counter)
        & (~vi_fallback)
        & batterystats_available
    )
    selected[batterystats_fallback] = out.loc[batterystats_fallback, "discharge_mah_batterystats"]
    source[batterystats_fallback] = "batterystats_dump"

    charge_counter_low_res = (
        (~perfetto_charge)
        & (~perfetto_vi_fallback)
        & (~perfetto_charge_low_res)
        & (~charge_counter)
        & (~vi_fallback)
        & (~batterystats_fallback)
        & charge_counter_available
    )
    selected[charge_counter_low_res] = out.loc[charge_counter_low_res, "discharge_mah_charge_counter"]
    source[charge_counter_low_res] = "charge_counter_low_resolution"
    duration_s.loc[charge_counter_low_res] = (
        out.loc[charge_counter_low_res, "measurement_window_s"]
        .fillna(out.loc[charge_counter_low_res, "runtime_s"])
    )

    out["selected_discharge_mah"] = selected
    out["selected_discharge_source"] = source
    out["selected_discharge_duration_s"] = duration_s
    return out


def add_drop_metrics(
    df: pd.DataFrame,
    *,
    capacity_mah: float,
    project_hours: float,
) -> pd.DataFrame:
    out = df.copy()
    out["selected_discharge_duration_h"] = out["selected_discharge_duration_s"] / 3600.0
    valid_duration = out["selected_discharge_duration_h"] > 0

    out["expected_battery_drop_pct"] = (out["selected_discharge_mah"] / capacity_mah) * 100.0
    out["discharge_rate_mah_per_h"] = np.nan
    out.loc[valid_duration, "discharge_rate_mah_per_h"] = (
        out.loc[valid_duration, "selected_discharge_mah"]
        / out.loc[valid_duration, "selected_discharge_duration_h"]
    )
    out["projected_discharge_mah"] = out["discharge_rate_mah_per_h"] * project_hours
    out["projected_battery_drop_pct"] = (out["projected_discharge_mah"] / capacity_mah) * 100.0

    if {"start_battery_pct", "end_battery_pct"}.issubset(out.columns):
        out["observed_battery_drop_pct"] = out["start_battery_pct"] - out["end_battery_pct"]
    elif {"perfetto_batt_capacity_start_pct", "perfetto_batt_capacity_end_pct"}.issubset(out.columns):
        out["observed_battery_drop_pct"] = (
            out["perfetto_batt_capacity_start_pct"] - out["perfetto_batt_capacity_end_pct"]
        )
    elif "perfetto_batt_capacity_drop_pct" in out.columns:
        out["observed_battery_drop_pct"] = out["perfetto_batt_capacity_drop_pct"]
    elif "observed_battery_drop_pct" not in out.columns:
        out["observed_battery_drop_pct"] = np.nan
    out["observed_battery_drop_pct"] = pd.to_numeric(
        out["observed_battery_drop_pct"], errors="coerce"
    )

    observed = out["observed_battery_drop_pct"].notna()
    out["verification_error_pct_points"] = np.nan
    if observed.any():
        out.loc[observed, "verification_error_pct_points"] = (
            out.loc[observed, "observed_battery_drop_pct"]
            - out.loc[observed, "expected_battery_drop_pct"]
        )
    return out


def automatic_group_columns(df: pd.DataFrame) -> list[str]:
    candidates = ["platform", "provider", "workload_class", "test_type", "model"]
    group_cols = [col for col in candidates if col in df.columns]
    return group_cols or ["selected_discharge_source"]


def summarise_runs(df: pd.DataFrame, group_cols: Iterable[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group_key, group_df in df.groupby(list(group_cols), dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        row = dict(zip(group_cols, group_key))
        observed_mask = group_df["observed_battery_drop_pct"].notna()

        row.update({
            "n_runs": len(group_df),
            "nonzero_discharge_runs": int((group_df["selected_discharge_mah"].fillna(0) > 0).sum()),
            "runtime_s_mean": group_df["runtime_s"].mean() if "runtime_s" in group_df.columns else np.nan,
            "selected_duration_s_mean": group_df["selected_discharge_duration_s"].mean(),
            "discharge_mah_mean": group_df["selected_discharge_mah"].mean(),
            "discharge_mah_std": group_df["selected_discharge_mah"].std(ddof=1),
            "drop_pct_mean": group_df["expected_battery_drop_pct"].mean(),
            "drop_pct_std": group_df["expected_battery_drop_pct"].std(ddof=1),
            "projected_discharge_mah_mean": group_df["projected_discharge_mah"].mean(),
            "projected_drop_pct_mean": group_df["projected_battery_drop_pct"].mean(),
            "projected_drop_pct_std": group_df["projected_battery_drop_pct"].std(ddof=1),
            "primary_discharge_source": group_df["selected_discharge_source"].mode().iat[0],
        })

        if observed_mask.any():
            row["observed_drop_pct_mean"] = group_df.loc[observed_mask, "observed_battery_drop_pct"].mean()
            row["verification_error_pct_points_mean"] = (
                group_df.loc[observed_mask, "verification_error_pct_points"].mean()
            )
        else:
            row["observed_drop_pct_mean"] = np.nan
            row["verification_error_pct_points_mean"] = np.nan

        rows.append(row)

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(list(group_cols)).reset_index(drop=True)
    return summary


def build_manual_frame(args: argparse.Namespace) -> pd.DataFrame:
    runtime_h = args.runtime_h
    if runtime_h is None and args.runtime_s is not None:
        runtime_h = args.runtime_s / 3600.0

    observed_drop_pct = args.observed_drop_pct
    if args.start_battery_pct is not None or args.end_battery_pct is not None:
        if args.start_battery_pct is None or args.end_battery_pct is None:
            raise ValueError("Provide both --start-battery-pct and --end-battery-pct together.")
        observed_drop_pct = args.start_battery_pct - args.end_battery_pct

    row = {
        "platform": "manual",
        "provider": "manual",
        "workload_class": "manual",
        "model": "manual_input",
        "runtime_s": runtime_h * 3600.0 if runtime_h is not None else np.nan,
        "selected_discharge_duration_s": runtime_h * 3600.0 if runtime_h is not None else np.nan,
        "selected_discharge_mah": float(args.discharge_mah),
        "selected_discharge_source": "manual_input",
        "observed_battery_drop_pct": observed_drop_pct,
    }
    return pd.DataFrame([row])


def output_stem_for_results(results_csv: Path) -> str:
    """Build a stable output stem that preserves the source directory context."""
    parent_name = results_csv.parent.name.strip()
    stem = results_csv.stem.strip()
    if not parent_name:
        return stem
    return f"{parent_name}_{stem}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert measured battery discharge (mAh) into expected battery drop (%).",
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help="Validation results CSV to analyse (default: batterystats repeatability results).",
    )
    parser.add_argument(
        "--dumps-dir",
        type=Path,
        default=DEFAULT_DUMPS_DIR,
        help="Directory containing batterystats dumps for capacity inference.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Validation config file. Used for battery capacity fallback.",
    )
    parser.add_argument(
        "--capacity-mah",
        type=float,
        default=None,
        help="Override the phone battery capacity in mAh.",
    )
    parser.add_argument(
        "--project-hours",
        type=float,
        default=1.0,
        help="Projection horizon in hours for the hourly-normalised estimate (default: 1.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write per-run and summary CSV outputs.",
    )
    parser.add_argument(
        "--group-by",
        nargs="+",
        default=None,
        help="Optional summary grouping columns. Defaults to provider/workload/model columns when present.",
    )
    parser.add_argument(
        "--discharge-mah",
        type=float,
        default=None,
        help="Calculator mode: measured discharge in mAh.",
    )
    parser.add_argument(
        "--runtime-h",
        type=float,
        default=None,
        help="Calculator mode: runtime in hours.",
    )
    parser.add_argument(
        "--runtime-s",
        type=float,
        default=None,
        help="Calculator mode: runtime in seconds.",
    )
    parser.add_argument(
        "--observed-drop-pct",
        type=float,
        default=None,
        help="Calculator mode: observed phone battery drop in percent points for comparison.",
    )
    parser.add_argument(
        "--start-battery-pct",
        type=float,
        default=None,
        help="Calculator mode: observed battery percent at start.",
    )
    parser.add_argument(
        "--end-battery-pct",
        type=float,
        default=None,
        help="Calculator mode: observed battery percent at end.",
    )
    return parser.parse_args()


def print_manual_report(df: pd.DataFrame, capacity_mah: float, project_hours: float):
    row = df.iloc[0]
    print("\n" + "=" * 68)
    print("  DISCHARGE VERIFICATION")
    print("=" * 68)
    print(f"  Battery capacity: {capacity_mah:.2f} mAh")
    print(f"  Measured discharge: {row['selected_discharge_mah']:.4f} mAh")
    print(f"  Expected battery drop for this run: {row['expected_battery_drop_pct']:.4f} %")

    if pd.notna(row["selected_discharge_duration_h"]) and row["selected_discharge_duration_h"] > 0:
        print(
            f"  Runtime used for rate normalisation: {row['selected_discharge_duration_h']:.4f} h"
        )
        print(f"  Discharge rate: {row['discharge_rate_mah_per_h']:.4f} mAh/h")
        print(
            f"  Projected battery drop over {project_hours:.2f} h: "
            f"{row['projected_battery_drop_pct']:.4f} %"
        )

    if pd.notna(row["observed_battery_drop_pct"]):
        print(f"  Observed battery drop: {row['observed_battery_drop_pct']:.4f} %")
        print(
            f"  Verification error: {row['verification_error_pct_points']:.4f} percentage points"
        )


def print_summary_report(summary_df: pd.DataFrame, capacity_mah: float, project_hours: float):
    print("\n" + "=" * 68)
    print("  DISCHARGE VERIFICATION SUMMARY")
    print("=" * 68)
    print(f"  Battery capacity used: {capacity_mah:.2f} mAh")
    print(f"  Projection horizon: {project_hours:.2f} h")
    print()
    cols = [
        col
        for col in [
            "provider",
            "workload_class",
            "test_type",
            "model",
            "n_runs",
            "discharge_mah_mean",
            "drop_pct_mean",
            "observed_drop_pct_mean",
            "verification_error_pct_points_mean",
            "projected_drop_pct_mean",
            "primary_discharge_source",
        ]
        if col in summary_df.columns
    ]
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(summary_df[cols].to_string(index=False))


def main():
    args = parse_args()

    if args.project_hours <= 0:
        raise ValueError("--project-hours must be > 0.")

    manual_mode = args.discharge_mah is not None
    if manual_mode and args.results_csv != DEFAULT_RESULTS_CSV:
        print("  Note: --discharge-mah provided, so calculator mode will ignore --results-csv.")

    capacity_mah, capacity_source = resolve_capacity(args)
    print(f"Using battery capacity: {capacity_mah:.2f} mAh ({capacity_source})")

    if manual_mode:
        per_run_df = build_manual_frame(args)
        per_run_df = add_drop_metrics(
            per_run_df, capacity_mah=capacity_mah, project_hours=args.project_hours
        )
        print_manual_report(per_run_df, capacity_mah, args.project_hours)
        return

    if not args.results_csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {args.results_csv}")

    raw_df = pd.read_csv(args.results_csv)
    if raw_df.empty:
        raise ValueError(f"No rows found in {_display_path(args.results_csv)}")

    if "runtime_s" not in raw_df.columns:
        raise ValueError("Results CSV must include a runtime_s column.")

    raw_df = augment_perfetto_rows_from_traces(raw_df, args.results_csv)
    enriched_df = choose_discharge_measurements(raw_df)
    enriched_df = add_drop_metrics(
        enriched_df,
        capacity_mah=capacity_mah,
        project_hours=args.project_hours,
    )

    group_cols = args.group_by or automatic_group_columns(enriched_df)
    summary_df = summarise_runs(enriched_df, group_cols)

    zero_like = (enriched_df["selected_discharge_mah"].fillna(0) <= 0).mean()
    if zero_like > 0.5:
        print(
            f"Warning: {zero_like * 100:.1f}% of rows have zero/empty discharge. "
            "Short runs can fall below the charge-counter resolution, so the "
            "hourly projection may be more stable on longer measurements."
        )

    median_duration_s = enriched_df["selected_discharge_duration_s"].median()
    if pd.notna(median_duration_s) and median_duration_s < 300:
        print(
            f"Note: median discharge window is only {median_duration_s:.1f}s. "
            "Projected 1-hour battery drop is still useful for comparison, but "
            "a true long-run verification is more trustworthy when the model is "
            "measured continuously for several minutes or for the full hour."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem_for_results(args.results_csv)
    per_run_path = args.output_dir / f"{stem}_per_run.csv"
    summary_path = args.output_dir / f"{stem}_summary.csv"
    enriched_df.to_csv(per_run_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"Loaded {len(raw_df)} rows from {_display_path(args.results_csv)}")
    print_summary_report(summary_df, capacity_mah, args.project_hours)
    print(f"\nPer-run table  -> {per_run_path}")
    print(f"Summary table  -> {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
