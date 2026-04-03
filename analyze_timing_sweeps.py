#!/usr/bin/env python3
"""
Perfetto timing-sweep analysis
==============================

Consumes the sweep summaries produced by ``run_perfetto_sweeps.py`` and
generates:
  * CV / drift plots for duration, warmup, silence, and cooldown sweeps
  * consolidated summary tables across all retained sweep runs
  * recommendation tables for shared / provider-specific timing profiles

Usage:
    python analyze_timing_sweeps.py
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

MPL_CACHE_DIR = Path("/tmp") / "validation_mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_RUNS_DIR = SCRIPT_DIR / "sweep_runs"
PLOTS_DIR = SCRIPT_DIR / "plots" / "timing_sweeps"
TABLES_DIR = SCRIPT_DIR / "tables"

SWEEP_PARAM = {
    "duration": "measurement_s",
    "warmup": "warmup_s",
    "silence": "silence_s",
    "cooldown": "cooldown_s",
}

SWEEP_LABEL = {
    "duration": "Measurement Duration (s)",
    "warmup": "Warmup Duration (s)",
    "silence": "Silence Duration (s)",
    "cooldown": "Cooldown Duration (s)",
}

PROVIDER_COLOURS = {
    "cpu": "#1f77b4",
    "nnapi": "#2ca02c",
}

WORKLOAD_STYLES = {
    "small": ":",
    "medium": "--",
    "heavy": "-",
}


plt.rcParams.update({
    "figure.dpi": 150,
    "figure.figsize": (12, 5.5),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _parse_source_order(name: str) -> int:
    match = re.search(r"perfetto_(\d{8}_\d{6})", name)
    if not match:
        return -1
    return int(match.group(1).replace("_", ""))


def load_sweep_rows() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for csv_path in sorted(SWEEP_RUNS_DIR.glob("perfetto_*/sweep_summary.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        df["source_dir"] = csv_path.parent.name
        df["source_order"] = _parse_source_order(csv_path.parent.name)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    merged["abs_mjperinf_drift_pct"] = merged["mjperinf_first_last_drift_pct"].abs()

    key_cols = [
        "sweep_type",
        "provider",
        "workload_class",
        "warmup_s",
        "silence_s",
        "measurement_s",
        "cooldown_s",
    ]
    merged = merged.sort_values("source_order")
    merged = merged.drop_duplicates(subset=key_cols, keep="last")
    return merged


def summarise_sweeps(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for sweep_type, sweep_df in df.groupby("sweep_type"):
        param_col = SWEEP_PARAM[sweep_type]
        provider_scopes = ["all"] + sorted(sweep_df["provider"].unique())
        for scope in provider_scopes:
            scope_df = sweep_df if scope == "all" else sweep_df[sweep_df["provider"] == scope]
            if scope_df.empty:
                continue
            for setting_value, grp in scope_df.groupby(param_col):
                rows.append({
                    "sweep_type": sweep_type,
                    "provider_scope": scope,
                    "setting_value": int(setting_value),
                    "n_series": len(grp),
                    "max_mjperinf_cv_pct": grp["mjperinf_cv_pct"].max(),
                    "mean_mjperinf_cv_pct": grp["mjperinf_cv_pct"].mean(),
                    "max_abs_drift_pct": grp["abs_mjperinf_drift_pct"].max(),
                    "mean_abs_drift_pct": grp["abs_mjperinf_drift_pct"].mean(),
                    "cycle_s_mean": grp["cycle_s"].mean(),
                })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(["sweep_type", "provider_scope", "setting_value"])
    return summary


def recommend_settings(summary_df: pd.DataFrame, tolerance_pct: float = 0.5) -> pd.DataFrame:
    rows: List[Dict] = []
    if summary_df.empty:
        return pd.DataFrame()

    for (sweep_type, provider_scope), grp in summary_df.groupby(["sweep_type", "provider_scope"]):
        grp = grp.sort_values("setting_value")
        best_max_cv = grp["max_mjperinf_cv_pct"].min()
        candidates = grp[grp["max_mjperinf_cv_pct"] <= best_max_cv + tolerance_pct].copy()
        candidates = candidates.sort_values(
            ["max_abs_drift_pct", "cycle_s_mean", "setting_value"],
            ascending=[True, True, True],
        )
        best = candidates.iloc[0]
        rows.append({
            "sweep_type": sweep_type,
            "provider_scope": provider_scope,
            "recommended_value": int(best["setting_value"]),
            "max_mjperinf_cv_pct": best["max_mjperinf_cv_pct"],
            "mean_mjperinf_cv_pct": best["mean_mjperinf_cv_pct"],
            "max_abs_drift_pct": best["max_abs_drift_pct"],
            "cycle_s_mean": best["cycle_s_mean"],
            "selection_rule": (
                f"lowest max CV, shortlist within {tolerance_pct:.1f} CV points, "
                "then lowest drift and shortest cycle"
            ),
        })

    recs = pd.DataFrame(rows)
    if not recs.empty:
        recs = recs.sort_values(["provider_scope", "sweep_type"])
    return recs


def build_profiles(recs_df: pd.DataFrame) -> pd.DataFrame:
    if recs_df.empty:
        return pd.DataFrame()

    label_map = {
        "warmup": "warmup_s",
        "silence": "silence_s",
        "duration": "measurement_s",
        "cooldown": "cooldown_s",
    }

    profiles: List[Dict] = []
    for provider_scope, grp in recs_df.groupby("provider_scope"):
        row: Dict[str, object] = {"provider_scope": provider_scope}
        for _, rec in grp.iterrows():
            row[label_map[rec["sweep_type"]]] = int(rec["recommended_value"])
        profiles.append(row)

    profile_df = pd.DataFrame(profiles)
    if not profile_df.empty:
        ordered_cols = ["provider_scope", "warmup_s", "silence_s", "measurement_s", "cooldown_s"]
        existing_cols = [c for c in ordered_cols if c in profile_df.columns]
        profile_df = profile_df[existing_cols].sort_values("provider_scope")
    return profile_df


def _workload_order(value: str) -> int:
    return {"small": 0, "medium": 1, "heavy": 2}.get(value, 99)


def _plot_metric_heatmap(
    ax: plt.Axes,
    sweep_df: pd.DataFrame,
    provider: str,
    sweep_type: str,
    param_col: str,
    metric_col: str,
    metric_label: str,
):
    provider_df = sweep_df[sweep_df["provider"] == provider].copy()
    workloads = sorted(provider_df["workload_class"].unique(), key=_workload_order)
    values = sorted(provider_df[param_col].unique())

    matrix = np.full((len(workloads), len(values)), np.nan)
    for i, workload in enumerate(workloads):
        for j, value in enumerate(values):
            match = provider_df[
                (provider_df["workload_class"] == workload) &
                (provider_df[param_col] == value)
            ]
            if not match.empty:
                matrix[i, j] = match.iloc[0][metric_col]

    masked = np.ma.masked_invalid(matrix)
    im = ax.imshow(masked, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([str(v) for v in values])
    ax.set_yticks(range(len(workloads)))
    ax.set_yticklabels(workloads)
    ax.set_xlabel(SWEEP_LABEL[sweep_type])
    ax.set_title(f"{provider.upper()} — {metric_label}")

    for i in range(len(workloads)):
        for j in range(len(values)):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            text_colour = "black" if val < np.nanmax(matrix) * 0.7 else "white"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=text_colour, fontsize=10)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_label)


def plot_sweep(df: pd.DataFrame, sweep_type: str):
    sweep_df = df[df["sweep_type"] == sweep_type].copy()
    if sweep_df.empty:
        return

    param_col = SWEEP_PARAM[sweep_type]
    sweep_df = sweep_df.sort_values(param_col)
    providers = sorted(sweep_df["provider"].unique())

    fig, axes = plt.subplots(2, len(providers), figsize=(6 * len(providers), 8), squeeze=False)
    for col, provider in enumerate(providers):
        _plot_metric_heatmap(
            axes[0, col], sweep_df, provider, sweep_type, param_col,
            "mjperinf_cv_pct", "mJ/inf CV (%)"
        )
        _plot_metric_heatmap(
            axes[1, col], sweep_df, provider, sweep_type, param_col,
            "abs_mjperinf_drift_pct", "|mJ/inf drift| (%)"
        )

    fig.suptitle(
        f"{sweep_type.title()} sweep — lower is better",
        fontsize=15,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = PLOTS_DIR / f"{sweep_type}_cv_drift_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Plot → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Perfetto timing sweeps")
    parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_sweep_rows()
    if df.empty:
        print("No sweep summary CSVs found.")
        return

    print(f"Loaded {len(df)} retained sweep rows from {SWEEP_RUNS_DIR}")

    summary_df = summarise_sweeps(df)
    recs_df = recommend_settings(summary_df)
    profiles_df = build_profiles(recs_df)

    summary_path = TABLES_DIR / "timing_sweep_summary.csv"
    recs_path = TABLES_DIR / "timing_recommendations.csv"
    profiles_path = TABLES_DIR / "timing_profiles.csv"

    summary_df.to_csv(summary_path, index=False)
    recs_df.to_csv(recs_path, index=False)
    profiles_df.to_csv(profiles_path, index=False)
    print(f"  ✓ Table → {summary_path}")
    print(f"  ✓ Table → {recs_path}")
    print(f"  ✓ Table → {profiles_path}")

    for sweep_type in ("duration", "warmup", "silence", "cooldown"):
        plot_sweep(df, sweep_type)

    print("\nRecommended timing profiles:")
    if profiles_df.empty:
        print("  (none)")
    else:
        print(profiles_df.to_string(index=False))


if __name__ == "__main__":
    main()
