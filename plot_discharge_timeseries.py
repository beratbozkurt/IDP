#!/usr/bin/env python3
"""
Plot cumulative battery drain over time for long-run discharge verification.

Supports:
  - Perfetto discharge runs
  - Batterystats/sysfs discharge runs

The main output is a figure showing cumulative discharge (mAh) over time.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

MPL_CACHE_DIR = Path("/tmp") / "validation_mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import batterystats_validation as bv
import perfetto_validation as pv


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

COLOURS = {
    "charge_counter": "#1f77b4",
    "selected_rails_est": "#2ca02c",
    "all_rails_est": "#9467bd",
    "all_rails_gap": "#d62728",
}


def _interp_series(times_ms: np.ndarray, values: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    return np.interp(grid_ms, times_ms.astype(float), values.astype(float))


def _prepare_track(counter_df: pd.DataFrame, track: str) -> Optional[pd.DataFrame]:
    out = counter_df[counter_df["track"] == track].copy()
    if out.empty:
        return None
    out = out.sort_values("time_ms").drop_duplicates(subset=["time_ms"], keep="last")
    if len(out) < 2:
        return None
    return out[["time_ms", "value"]].reset_index(drop=True)


def _perfetto_charge_series(row: pd.Series, battery_df: pd.DataFrame) -> pd.DataFrame:
    start_ms = float(row["meas_start_boot_ms"])
    end_ms = float(row["meas_end_boot_ms"])
    charge_df = _prepare_track(battery_df, "batt.charge_uah")
    capacity_df = _prepare_track(battery_df, "batt.capacity_pct")

    if charge_df is None:
        raise ValueError("Perfetto trace does not contain batt.charge_uah.")

    mask = (charge_df["time_ms"] >= start_ms) & (charge_df["time_ms"] <= end_ms)
    grid_ms = np.unique(np.concatenate((
        np.array([start_ms, end_ms]),
        charge_df.loc[mask, "time_ms"].to_numpy(dtype=float),
    )))
    charge_uah = _interp_series(
        charge_df["time_ms"].to_numpy(dtype=float),
        charge_df["value"].to_numpy(dtype=float),
        grid_ms,
    )
    charge_start = charge_uah[0]
    out = pd.DataFrame({
        "elapsed_s": (grid_ms - start_ms) / 1000.0,
        "charge_counter_mah": np.maximum(charge_start - charge_uah, 0.0) / 1000.0,
    })

    if capacity_df is not None:
        cap_values = _interp_series(
            capacity_df["time_ms"].to_numpy(dtype=float),
            capacity_df["value"].to_numpy(dtype=float),
            grid_ms,
        )
        out["battery_pct_trace_drop"] = np.maximum(cap_values[0] - cap_values, 0.0)

    return out


def _perfetto_selected_rail_series(
    row: pd.Series,
    power_df: pd.DataFrame,
    avg_voltage_v: float,
    rails: list[str],
) -> Optional[pd.Series]:
    if power_df is None or power_df.empty or not np.isfinite(avg_voltage_v) or avg_voltage_v <= 0:
        return None

    start_ms = float(row["meas_start_boot_ms"])
    end_ms = float(row["meas_end_boot_ms"])
    df = power_df.copy()
    if rails:
        df = df[df["rail"].apply(lambda r: any(sub in str(r) for sub in rails))]
    if df.empty:
        return None

    grid_ms = np.array([start_ms, end_ms], dtype=float)
    for _, grp in df.groupby("rail"):
        times = grp["time_ms"].to_numpy(dtype=float)
        if start_ms < times.min() or end_ms > times.max():
            continue
        mask = (times >= start_ms) & (times <= end_ms)
        grid_ms = np.unique(np.concatenate((grid_ms, times[mask])))

    if len(grid_ms) < 2:
        return None

    cumulative_energy_j = np.zeros_like(grid_ms, dtype=float)
    for _, grp in df.groupby("rail"):
        grp = grp.sort_values("time_ms").drop_duplicates(subset=["time_ms"], keep="last")
        times = grp["time_ms"].to_numpy(dtype=float)
        values = grp["energy_uws"].to_numpy(dtype=float)
        if start_ms < times.min() or end_ms > times.max():
            continue
        interp = _interp_series(times, values, grid_ms)
        cumulative_energy_j += (interp - interp[0]) / 1e6

    cumulative_mah = cumulative_energy_j / (avg_voltage_v * 3.6)
    return pd.Series(cumulative_mah, index=grid_ms)


def _batterystats_charge_series(row: pd.Series, poll_df: pd.DataFrame) -> pd.DataFrame:
    start_ms = float(row["meas_start_boot_ms"])
    end_ms = float(row["meas_end_boot_ms"])
    df = poll_df.sort_values("time_boot_ms").drop_duplicates(subset=["time_boot_ms"], keep="last")
    if df.empty or len(df) < 2:
        raise ValueError("Battery polling CSV does not contain enough samples.")

    # Allow tiny boundary mismatches (clock/capture jitter) when selecting
    # the bracketing samples around the benchmark window.
    boundary_tolerance_ms = 1000.0

    before = df[df["time_boot_ms"] <= start_ms]
    after = df[df["time_boot_ms"] >= end_ms]
    if before.empty:
        first_t = float(df["time_boot_ms"].iloc[0])
        if abs(first_t - start_ms) <= boundary_tolerance_ms:
            i_start = df.index[0]
        else:
            raise ValueError("Battery polling CSV does not bracket the measurement window.")
    else:
        i_start = before.index[-1]

    if after.empty:
        last_t = float(df["time_boot_ms"].iloc[-1])
        if abs(last_t - end_ms) <= boundary_tolerance_ms:
            i_end = df.index[-1]
        else:
            raise ValueError("Battery polling CSV does not bracket the measurement window.")
    else:
        i_end = after.index[0]

    if i_end < i_start:
        raise ValueError("Battery polling CSV window bounds are inconsistent.")

    window = df.loc[i_start:i_end, ["time_boot_ms", "charge_uah"]].copy()
    grid_ms = window["time_boot_ms"].to_numpy(dtype=float)
    if grid_ms[0] != start_ms:
        grid_ms = np.insert(grid_ms, 0, start_ms)
    if grid_ms[-1] != end_ms:
        grid_ms = np.append(grid_ms, end_ms)
    grid_ms = np.unique(grid_ms)

    charge_uah = _interp_series(
        df["time_boot_ms"].to_numpy(dtype=float),
        df["charge_uah"].to_numpy(dtype=float),
        grid_ms,
    )

    charge_start = charge_uah[0]

    return pd.DataFrame({
        "elapsed_s": (grid_ms - start_ms) / 1000.0,
        "charge_counter_mah": np.maximum(charge_start - charge_uah, 0.0) / 1000.0,
    })


def _load_run_row(run_dir: Path) -> pd.Series:
    csv_path = run_dir / "discharge_verification_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing results CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Empty results CSV: {csv_path}")
    return df.iloc[0]


def _detect_method(run_dir: Path, row: pd.Series) -> str:
    if any(run_dir.glob("*.perfetto-trace")) or "perfetto_batt_discharge_mah" in row.index:
        return "perfetto"
    if (run_dir / "battery_polling.csv").exists() or "selected_discharge_method" in row.index:
        return "batterystats"
    raise ValueError(f"Could not detect run type for {run_dir}")


def build_series(run_dir: Path, config_path: Path) -> tuple[pd.Series, pd.DataFrame, str]:
    row = _load_run_row(run_dir)
    method = _detect_method(run_dir, row)

    capacity_mah = float(row.get("battery_capacity_mah", np.nan))
    if not np.isfinite(capacity_mah) or capacity_mah <= 0:
        raise ValueError("battery_capacity_mah is missing from the run CSV.")

    if method == "perfetto":
        trace_candidates = list(run_dir.glob("*.perfetto-trace"))
        trace_path = Path(row.get("trace_path", trace_candidates[0] if trace_candidates else ""))
        if not trace_path.exists():
            raise FileNotFoundError(f"Perfetto trace not found: {trace_path}")

        cfg = pv.load_config(config_path)
        pv.CFG = cfg
        pv.PIXEL = cfg["pixel"]
        battery_df = pv.extract_battery_counters_from_trace(trace_path, verbose=False)
        if battery_df is None or battery_df.empty:
            raise ValueError("No Perfetto battery counters were extracted from the trace.")
        series = _perfetto_charge_series(row, battery_df)

        power_df = pv.extract_power_from_trace(trace_path, verbose=False)
        rails = pv.PIXEL.get("power_rails", [])
        rail_curve = _perfetto_selected_rail_series(
            row,
            power_df,
            float(row.get("perfetto_batt_avg_voltage_v", np.nan)),
            rails,
        )
        if rail_curve is not None:
            rail_df = pd.DataFrame({
                "elapsed_s": (rail_curve.index.to_numpy(dtype=float) - float(row["meas_start_boot_ms"])) / 1000.0,
                "selected_rails_est_mah": rail_curve.to_numpy(dtype=float),
            })
            series = pd.merge(series, rail_df, on="elapsed_s", how="outer").sort_values("elapsed_s")
            series = series.interpolate(limit_direction="both")

        all_rail_curve = _perfetto_selected_rail_series(
            row,
            power_df,
            float(row.get("perfetto_batt_avg_voltage_v", np.nan)),
            [],
        )
        if all_rail_curve is not None:
            all_rail_df = pd.DataFrame({
                "elapsed_s": (all_rail_curve.index.to_numpy(dtype=float) - float(row["meas_start_boot_ms"])) / 1000.0,
                "all_rails_est_mah": all_rail_curve.to_numpy(dtype=float),
            })
            series = pd.merge(series, all_rail_df, on="elapsed_s", how="outer").sort_values("elapsed_s")
            series = series.interpolate(limit_direction="both")

        if {"charge_counter_mah", "all_rails_est_mah"}.issubset(series.columns):
            series["charge_counter_minus_all_rails_mah"] = np.maximum(
                series["charge_counter_mah"] - series["all_rails_est_mah"],
                0.0,
            )
        if {"charge_counter_mah", "selected_rails_est_mah"}.issubset(series.columns):
            series["charge_counter_minus_selected_rails_mah"] = np.maximum(
                series["charge_counter_mah"] - series["selected_rails_est_mah"],
                0.0,
            )

    else:
        poll_csv = run_dir / "battery_polling.csv"
        if not poll_csv.exists():
            raise FileNotFoundError(f"Battery polling CSV not found: {poll_csv}")
        poll_df = pd.read_csv(poll_csv)
        series = _batterystats_charge_series(row, poll_df)

    return row, series, method


def plot_run(
    run_dir: Path,
    series: pd.DataFrame,
    row: pd.Series,
    method: str,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(1, 1, figsize=(11, 5.5))

    elapsed_min = series["elapsed_s"] / 60.0
    title = f"{method.capitalize()} discharge integration: {row['provider']} / {row['model']}"
    fig.suptitle(title)

    if "charge_counter_mah" in series.columns:
        ax.plot(elapsed_min, series["charge_counter_mah"], label="Charge counter", color=COLOURS["charge_counter"], linewidth=2.0)
    if "selected_rails_est_mah" in series.columns:
        ax.plot(elapsed_min, series["selected_rails_est_mah"], label="Selected rails mAh est.", color=COLOURS["selected_rails_est"], linewidth=1.8, linestyle="--")
    if "all_rails_est_mah" in series.columns:
        ax.plot(elapsed_min, series["all_rails_est_mah"], label="All rails mAh est.", color=COLOURS["all_rails_est"], linewidth=1.8, linestyle="-.")
    if "charge_counter_minus_all_rails_mah" in series.columns:
        ax.plot(
            elapsed_min,
            series["charge_counter_minus_all_rails_mah"],
            label="Charge counter - all rails",
            color=COLOURS["all_rails_gap"],
            linewidth=1.7,
            linestyle=":",
        )
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Cumulative discharge (mAh)")
    ax.legend(loc="upper left")

    summary_lines = []
    if "charge_counter_mah" in series.columns:
        summary_lines.append(f"Charge counter: {series['charge_counter_mah'].iloc[-1]:.2f} mAh")
    if "selected_rails_est_mah" in series.columns:
        summary_lines.append(f"Selected rails: {series['selected_rails_est_mah'].iloc[-1]:.2f} mAh est.")
    if "all_rails_est_mah" in series.columns:
        summary_lines.append(f"All rails: {series['all_rails_est_mah'].iloc[-1]:.2f} mAh est.")
    if "charge_counter_minus_all_rails_mah" in series.columns:
        summary_lines.append(f"Gap (charge - all rails): {series['charge_counter_minus_all_rails_mah'].iloc[-1]:.2f} mAh")
    ax.text(
        0.99,
        0.02,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    fig.tight_layout()

    out_png = run_dir / "discharge_timeseries.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    out_csv = run_dir / "discharge_timeseries.csv"
    series.to_csv(out_csv, index=False)
    return out_png, out_csv


def _summary_label(row: pd.Series, duration_min: float) -> str:
    return f"{duration_min:.0f} min run"


def _load_perfetto_summary_rows(
    run_root: Path,
    config_path: Path,
) -> pd.DataFrame:
    run_dirs = sorted(
        p for p in run_root.iterdir()
        if p.is_dir() and (p / "discharge_verification_results.csv").exists()
    )
    if not run_dirs:
        raise FileNotFoundError(f"No discharge-verification runs found under {run_root}")

    rows = []
    for run_dir in run_dirs:
        row, series, method = build_series(run_dir, config_path)
        if method != "perfetto":
            continue

        duration_min = float(series["elapsed_s"].max()) / 60.0
        selected_mah = float(series["selected_rails_est_mah"].iloc[-1]) if "selected_rails_est_mah" in series.columns else np.nan
        all_rails_mah = float(series["all_rails_est_mah"].iloc[-1]) if "all_rails_est_mah" in series.columns else np.nan
        perfetto_batt_mah = float(row.get("perfetto_batt_discharge_mah", np.nan))
        device_mah = float(row.get("device_discharge_mah", np.nan))

        rows.append({
            "run_dir": run_dir.name,
            "duration_min": duration_min,
            "provider": row.get("provider", ""),
            "model": row.get("model", ""),
            "selected_rails_est_mah": selected_mah,
            "all_rails_est_mah": all_rails_mah,
            "perfetto_batt_discharge_mah": perfetto_batt_mah,
            "device_discharge_mah": device_mah,
            "selected_vs_perfetto_ratio": (
                selected_mah / perfetto_batt_mah
                if np.isfinite(selected_mah) and np.isfinite(perfetto_batt_mah) and perfetto_batt_mah > 0
                else np.nan
            ),
            "selected_rails_gap_mah": (
                perfetto_batt_mah - selected_mah
                if np.isfinite(selected_mah) and np.isfinite(perfetto_batt_mah)
                else np.nan
            ),
            "all_rails_vs_perfetto_ratio": (
                all_rails_mah / perfetto_batt_mah
                if np.isfinite(all_rails_mah) and np.isfinite(perfetto_batt_mah) and perfetto_batt_mah > 0
                else np.nan
            ),
            "all_rails_gap_mah": (
                perfetto_batt_mah - all_rails_mah
                if np.isfinite(all_rails_mah) and np.isfinite(perfetto_batt_mah)
                else np.nan
            ),
            "perfetto_vs_device_ratio": (
                perfetto_batt_mah / device_mah
                if np.isfinite(perfetto_batt_mah) and np.isfinite(device_mah) and device_mah > 0
                else np.nan
            ),
        })

    if not rows:
        raise ValueError(f"No perfetto discharge runs found under {run_root}")

    return pd.DataFrame(rows).sort_values("duration_min").reset_index(drop=True)


def plot_perfetto_summary(
    run_root: Path,
    config_path: Path,
    out_path: Path,
    *,
    in_trace_only: bool = False,
) -> tuple[Path, Path]:
    summary = _load_perfetto_summary_rows(run_root, config_path)
    selected_ratio_mean = float(summary["selected_vs_perfetto_ratio"].mean())
    all_rails_ratio_mean = float(summary["all_rails_vs_perfetto_ratio"].mean())
    all_rails_gap_mean = float(summary["all_rails_gap_mah"].mean())
    x_gap = summary["perfetto_batt_discharge_mah"].to_numpy(dtype=float)
    y_gap_all = summary["all_rails_gap_mah"].to_numpy(dtype=float)
    y_gap_selected = summary["selected_rails_gap_mah"].to_numpy(dtype=float)
    gap_line_x = np.linspace(0.0, float(np.nanmax(x_gap) * 1.05), 100) if len(x_gap) else np.array([0.0, 1.0])

    all_gap_slope, all_gap_intercept = np.polyfit(x_gap, y_gap_all, 1)
    all_gap_pred = all_gap_slope * x_gap + all_gap_intercept
    all_gap_ss_res = float(np.sum((y_gap_all - all_gap_pred) ** 2))
    all_gap_ss_tot = float(np.sum((y_gap_all - np.mean(y_gap_all)) ** 2))
    all_gap_r2 = 1.0 - (all_gap_ss_res / all_gap_ss_tot) if all_gap_ss_tot > 0 else np.nan

    selected_gap_slope, selected_gap_intercept = np.polyfit(x_gap, y_gap_selected, 1)
    selected_gap_pred = selected_gap_slope * x_gap + selected_gap_intercept
    selected_gap_ss_res = float(np.sum((y_gap_selected - selected_gap_pred) ** 2))
    selected_gap_ss_tot = float(np.sum((y_gap_selected - np.mean(y_gap_selected)) ** 2))
    selected_gap_r2 = 1.0 - (selected_gap_ss_res / selected_gap_ss_tot) if selected_gap_ss_tot > 0 else np.nan

    if in_trace_only:
        fig, ax_trace = plt.subplots(1, 1, figsize=(8.6, 5.8))
    else:
        fig, (ax_trace, ax_gap) = plt.subplots(
            2, 1, figsize=(8.6, 8.0), gridspec_kw={"height_ratios": [3.0, 1.5]}
        )

    max_trace = np.nanmax([
        summary["perfetto_batt_discharge_mah"].max(),
        summary["selected_rails_est_mah"].max(),
        summary["all_rails_est_mah"].max(),
    ])
    limit_trace = max_trace * 1.08 if np.isfinite(max_trace) and max_trace > 0 else 1.0

    ax_trace.scatter(
        summary["perfetto_batt_discharge_mah"],
        summary["selected_rails_est_mah"],
        s=70,
        color=COLOURS["selected_rails_est"],
        label="Selected rails",
        zorder=3,
    )
    if summary["all_rails_est_mah"].notna().any():
        ax_trace.scatter(
            summary["perfetto_batt_discharge_mah"],
            summary["all_rails_est_mah"],
            s=70,
            color=COLOURS["all_rails_est"],
            label="All rails",
            marker="s",
            zorder=3,
        )
    ax_trace.plot(
        [0, limit_trace],
        [0, limit_trace * selected_ratio_mean],
        color=COLOURS["selected_rails_est"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        label=f"Selected mean ({selected_ratio_mean:.2f}x)",
    )
    if np.isfinite(all_rails_ratio_mean):
        ax_trace.plot(
            [0, limit_trace],
            [0, limit_trace * all_rails_ratio_mean],
            color=COLOURS["all_rails_est"],
            linestyle="-.",
            linewidth=1.5,
            alpha=0.9,
            label=f"All rails mean ({all_rails_ratio_mean:.2f}x)",
        )
    ax_trace.plot([0, limit_trace], [0, limit_trace], color="#444444", linestyle=":", linewidth=1.5, label="1:1")
    ax_trace.set_xlim(0, limit_trace)
    ax_trace.set_ylim(0, limit_trace)
    ax_trace.set_xlabel("Perfetto battery discharge (mAh)")
    ax_trace.set_ylabel("Rail-derived discharge estimate (mAh)")
    ax_trace.set_title("In-Trace Comparison")
    ax_trace.legend(loc="upper left")

    for _, row in summary.iterrows():
        label = f"{row['duration_min']:.0f}m"
        ax_trace.annotate(
            label,
            (row["perfetto_batt_discharge_mah"], row["selected_rails_est_mah"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8.5,
            color=COLOURS["selected_rails_est"],
        )
        if np.isfinite(row["all_rails_est_mah"]):
            ax_trace.annotate(
                label,
                (row["perfetto_batt_discharge_mah"], row["all_rails_est_mah"]),
                textcoords="offset points",
                xytext=(5, -11),
                fontsize=8.5,
                color=COLOURS["all_rails_est"],
            )

    fig.suptitle("Perfetto rail vs battery discharge summary", fontsize=14)
    ax_trace.text(
        0.03,
        0.97,
        (
            f"Selected rails mean: {selected_ratio_mean:.2f}x\n"
            f"All rails mean: {all_rails_ratio_mean:.2f}x"
        ),
        transform=ax_trace.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    if not in_trace_only:
        ax_gap.scatter(
            summary["perfetto_batt_discharge_mah"],
            summary["all_rails_gap_mah"],
            color=COLOURS["all_rails_gap"],
            s=68,
            label=f"All-rails gap (R²={all_gap_r2:.3f})",
            zorder=3,
        )
        ax_gap.scatter(
            summary["perfetto_batt_discharge_mah"],
            summary["selected_rails_gap_mah"],
            color=COLOURS["selected_rails_est"],
            s=62,
            marker="^",
            label=f"Selected-rails gap (R²={selected_gap_r2:.3f})",
            zorder=3,
        )
        ax_gap.plot(
            gap_line_x,
            all_gap_slope * gap_line_x + all_gap_intercept,
            color=COLOURS["all_rails_gap"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
        )
        ax_gap.plot(
            gap_line_x,
            selected_gap_slope * gap_line_x + selected_gap_intercept,
            color=COLOURS["selected_rails_est"],
            linestyle=":",
            linewidth=1.6,
            alpha=0.95,
        )
        ax_gap.set_xlim(0, float(gap_line_x.max()) if len(gap_line_x) else 1.0)
        ax_gap.set_ylabel("Gap to Perfetto battery (mAh)")
        ax_gap.set_xlabel("Perfetto battery discharge (mAh)")
        ax_gap.set_title("Gap Increases With Total Consumption")
        ax_gap.legend(loc="upper left")
        for _, row in summary.iterrows():
            label = f"{row['duration_min']:.0f}m"
            if np.isfinite(row["all_rails_gap_mah"]):
                ax_gap.annotate(
                    label,
                    (row["perfetto_batt_discharge_mah"], row["all_rails_gap_mah"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8.5,
                    color=COLOURS["all_rails_gap"],
                )
            if np.isfinite(row["selected_rails_gap_mah"]):
                ax_gap.annotate(
                    label,
                    (row["perfetto_batt_discharge_mah"], row["selected_rails_gap_mah"]),
                    textcoords="offset points",
                    xytext=(5, -10),
                    fontsize=8.5,
                    color=COLOURS["selected_rails_est"],
                )

        fig.text(
            0.5,
            0.02,
            (
                f"Selected rails / Perfetto battery mean = {selected_ratio_mean:.3f}   |   "
                f"All rails / Perfetto battery mean = {all_rails_ratio_mean:.3f}   |   "
                f"Mean all-rails gap = {all_rails_gap_mean:.1f} mAh   |   "
                f"All-rails gap fit R² = {all_gap_r2:.3f}"
            ),
            ha="center",
            va="bottom",
            fontsize=10,
        )
        fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    out_csv = out_path.with_suffix(".csv")
    summary.to_csv(out_csv, index=False)
    return out_path, out_csv


def plot_batterystats_summary(
    run_root: Path,
    config_path: Path,
    out_path: Path,
) -> Path:
    run_dirs = sorted(
        p for p in run_root.iterdir()
        if p.is_dir() and (p / "discharge_verification_results.csv").exists()
    )
    if not run_dirs:
        raise FileNotFoundError(f"No discharge-verification runs found under {run_root}")

    runs = []
    for run_dir in run_dirs:
        row, series, method = build_series(run_dir, config_path)
        if method != "batterystats":
            continue
        duration_min = float(series["elapsed_s"].max()) / 60.0
        final_mah = float(series["charge_counter_mah"].iloc[-1])
        runs.append((run_dir, row, series, duration_min, final_mah))

    if not runs:
        raise ValueError(f"No batterystats discharge runs found under {run_root}")

    runs.sort(key=lambda item: item[3], reverse=True)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    cmap = plt.get_cmap("tab10")
    max_duration_min = max(item[3] for item in runs)
    shorter_runs = [item[3] for item in runs if item[3] < max_duration_min]
    zoom_end_min = min(
        max_duration_min,
        max(12.0, (max(shorter_runs) + 1.0) if shorter_runs else max_duration_min / 4.0),
    )

    legend_handles = []
    legend_labels = []

    for idx, (_, row, series, duration_min, final_mah) in enumerate(runs):
        colour = cmap(idx % 10)
        elapsed_min = series["elapsed_s"] / 60.0
        label = f"{_summary_label(row, duration_min)} | {final_mah:.1f} mAh"

        line_full, = ax_full.plot(
            elapsed_min,
            series["charge_counter_mah"],
            color=colour,
            linewidth=2.2,
        )
        ax_zoom.plot(
            elapsed_min,
            series["charge_counter_mah"],
            color=colour,
            linewidth=2.2,
        )

        ax_full.scatter(
            [elapsed_min.iloc[-1]],
            [series["charge_counter_mah"].iloc[-1]],
            color=colour,
            s=24,
            zorder=4,
        )
        ax_full.annotate(
            f"{duration_min:.0f} min",
            (elapsed_min.iloc[-1], series["charge_counter_mah"].iloc[-1]),
            textcoords="offset points",
            xytext=(6, -2),
            fontsize=9,
            color=colour,
        )

        legend_handles.append(line_full)
        legend_labels.append(label)

    ax_full.set_title("Full Duration")
    ax_full.set_xlabel("Elapsed time (minutes)")
    ax_full.set_ylabel("Cumulative discharge (mAh)")

    ax_zoom.set_title(f"Early-Time Zoom (0-{zoom_end_min:.0f} min)")
    ax_zoom.set_xlabel("Elapsed time (minutes)")
    ax_zoom.set_xlim(0, zoom_end_min)

    fig.suptitle("Batterystats discharge verification: all runs", fontsize=14)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=min(3, len(legend_labels)),
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot cumulative battery drain over time for a long-run discharge verification folder.")
    parser.add_argument("--run-dir", type=Path, help="Path to one perfetto_discharge_runs/* or batterystats_discharge_runs/* folder.")
    parser.add_argument(
        "--summary-run-root",
        type=Path,
        help="Directory containing discharge-verification run folders to combine into one summary plot.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output PNG path for summary mode. Defaults to a method-specific file under <summary-run-root>.",
    )
    parser.add_argument(
        "--perfetto-in-trace-only",
        action="store_true",
        help="For Perfetto summary mode, plot only the in-trace rail-vs-battery comparison and omit the gap panel.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to validation_config.yaml")
    args = parser.parse_args()

    if bool(args.run_dir) == bool(args.summary_run_root):
        raise ValueError("Pass exactly one of --run-dir or --summary-run-root.")

    if args.summary_run_root:
        run_root = args.summary_run_root.resolve()
        run_dirs = sorted(
            p for p in run_root.iterdir()
            if p.is_dir() and (p / "discharge_verification_results.csv").exists()
        )
        if not run_dirs:
            raise FileNotFoundError(f"No discharge-verification runs found under {run_root}")

        first_row = pd.read_csv(run_dirs[0] / "discharge_verification_results.csv").iloc[0]
        method = _detect_method(run_dirs[0], first_row)
        default_name = (
            "perfetto_discharge_summary.png"
            if method == "perfetto"
            else "batterystats_discharge_summary.png"
        )
        out_path = args.out.resolve() if args.out is not None else run_root / default_name
        if method == "perfetto":
            saved_png, saved_csv = plot_perfetto_summary(
                run_root,
                args.config,
                out_path,
                in_trace_only=args.perfetto_in_trace_only,
            )
            print(f"Saved combined plot -> {saved_png}")
            print(f"Saved summary CSV -> {saved_csv}")
        else:
            saved = plot_batterystats_summary(run_root, args.config, out_path)
            print(f"Saved combined plot -> {saved}")
        return

    run_dir = args.run_dir.resolve()
    row, series, method = build_series(run_dir, args.config)
    out_png, out_csv = plot_run(run_dir, series, row, method)
    print(f"Saved plot -> {out_png}")
    print(f"Saved series CSV -> {out_csv}")


if __name__ == "__main__":
    main()
