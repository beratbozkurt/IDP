#!/usr/bin/env python3
"""
Unified Validation Analysis — Repeatability & Sensitivity
==========================================================
Reads standardised CSVs from both measurement methodologies:
  • Pixel / Perfetto   → perfetto_results/{repeatability,sensitivity}_results.csv
  • MacBook / CodeCarbon → codecarbon_results/{repeatability,sensitivity}_results.csv

Computes:
  1. Repeatability  →  Coefficient of Variation (CV = σ/μ) for mJ/inf and runtime
  2. Sensitivity    →  Coefficient of Determination (R²) for mJ/inf vs MAC / param size

Generates publication-quality plots:
  • Bar plot with 95 % CI error bars  (mJ/inf vs workload class, grouped by provider)
  • mJ/inf vs scaling parameter with linear fit (sensitivity)
  • Summary tables with CV / R² classification

Usage:
    python analyze_validation.py                    # full analysis
    python analyze_validation.py --only repeat      # repeatability only
    python analyze_validation.py --only sensitivity  # sensitivity only
"""

import argparse
import os
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
MPL_CACHE_DIR = Path("/tmp") / "validation_mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PERFETTO_DIR = SCRIPT_DIR / "perfetto_results"
DEFAULT_CODECARBON_DIR = SCRIPT_DIR / "codecarbon_results"
DEFAULT_BATTERYSTATS_DIR = SCRIPT_DIR / "batterystats_results"
PLOTS_DIR = SCRIPT_DIR / "plots"
TABLES_DIR = SCRIPT_DIR / "tables"

# ── Visual style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})
COLOURS = {
    "cpu": "#1f77b4",
    "coreml": "#ff7f0e",
    "nnapi": "#2ca02c",
    "CPP": "#1f77b4",
}


# ══════════════════════════════════════════════════════════════════════════
#  1.  REPEATABILITY  ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def classify_cv(cv_pct: float) -> str:
    if cv_pct < 5:
        return "Excellent (<5 %)"
    elif cv_pct < 10:
        return "Acceptable (5–10 %)"
    elif cv_pct < 20:
        return "Marginal (10–20 %)"
    else:
        return "Poor (>20 %)"


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(SCRIPT_DIR))
    except ValueError:
        return str(path)


def _load_csvs(result_dirs: Iterable[Path], filename: str) -> pd.DataFrame:
    frames = []
    for src in result_dirs:
        p = src / filename
        if p.exists():
            df = pd.read_csv(p)
            print(f"  Loaded {len(df)} rows from {_display_path(p)}")
            frames.append(df)
    if not frames:
        print(f"  ⚠  No {filename} data found.")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_repeatability(result_dirs: Iterable[Path]) -> pd.DataFrame:
    """Load and concatenate repeatability CSVs from all sources."""
    return _load_csvs(result_dirs, "repeatability_results.csv")


def analyze_repeatability(df: pd.DataFrame):
    """Compute CV and produce plots / tables."""
    if df.empty:
        return

    print("\n" + "=" * 70)
    print("  REPEATABILITY  ANALYSIS")
    print("=" * 70)

    # Focus on the final target metric (mJ/inf) and runtime as a secondary signal.
    metrics = ["mjperinf", "usperinf"]
    metric_labels = {
        "mjperinf": "Energy per inference (mJ)",
        "usperinf": "Inference time (μs)",
    }

    # ── Compute CV per (platform, provider, workload_class) ───────────
    groups = df.groupby(["platform", "provider", "workload_class"])
    cv_rows = []

    for (plat, prov, wc), grp in groups:
        row = {"platform": plat, "provider": prov, "workload_class": wc,
               "n_reps": len(grp)}
        for m in metrics:
            vals = grp[m].dropna()
            if len(vals) < 2:
                row[f"{m}_mean"] = vals.mean() if len(vals) else np.nan
                row[f"{m}_std"] = np.nan
                row[f"{m}_cv_pct"] = np.nan
                row[f"{m}_class"] = "N/A"
            else:
                mu = vals.mean()
                sigma = vals.std(ddof=1)
                cv = (sigma / mu * 100) if mu != 0 else np.nan
                row[f"{m}_mean"] = mu
                row[f"{m}_std"] = sigma
                row[f"{m}_cv_pct"] = cv
                row[f"{m}_class"] = classify_cv(cv) if not np.isnan(cv) else "N/A"
        cv_rows.append(row)

    cv_df = pd.DataFrame(cv_rows)

    # ── Print table ───────────────────────────────────────────────────
    print("\nCoefficient of Variation (CV = σ/μ × 100 %):\n")
    for _, r in cv_df.iterrows():
        print(f"  {r['platform']:25s} | {r['provider']:6s} | {r['workload_class']:8s} "
              f"| n={r['n_reps']:2.0f}")
        for m in metrics:
            cv_val = r[f"{m}_cv_pct"]
            cls = r[f"{m}_class"]
            mean_val = r[f"{m}_mean"]
            std_val = r[f"{m}_std"]
            cv_str = f"{cv_val:.2f} %" if not np.isnan(cv_val) else "N/A"
            print(f"      {metric_labels[m]:12s}  mean={mean_val:.4g}  "
                  f"std={std_val:.4g}  CV={cv_str}  [{cls}]")
        print()

    # ── Save table ────────────────────────────────────────────────────
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(TABLES_DIR / "repeatability_cv.csv", index=False)
    print(f"  ✓ Table → {TABLES_DIR / 'repeatability_cv.csv'}")

    # ── Plot: bar chart with 95 % CI error bars ──────────────────────
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_repeatability_bars(
        df, cv_df, metric="mjperinf", ylabel="Energy per inference (mJ)", include_detail=True
    )
    _plot_repeatability_bars(
        df, cv_df, metric="usperinf", ylabel="Inference time (μs)", include_detail=False
    )


def _plot_repeatability_bars(df: pd.DataFrame, cv_df: pd.DataFrame, 
                             metric: str = "mjperinf", ylabel: str = "Energy per inference (mJ)",
                             include_detail: bool = False):
    """Bar plot: metric vs workload class, grouped by (platform, provider)."""
    combos = df.groupby(["platform", "provider"]).size().reset_index()[
        ["platform", "provider"]
    ]

    fig, axes = plt.subplots(1, len(combos), figsize=(6 * len(combos), 5),
                             sharey=False, squeeze=False)
    axes = axes.flatten()

    for idx, (_, combo) in enumerate(combos.iterrows()):
        ax = axes[idx]
        plat, prov = combo["platform"], combo["provider"]
        sub = df[(df["platform"] == plat) & (df["provider"] == prov)]
        classes = sorted(sub["workload_class"].unique(),
                         key=lambda x: {"small": 0, "medium": 1, "heavy": 2}.get(x, 3))

        means, ci95s, cvs = [], [], []
        for wc in classes:
            vals = sub[sub["workload_class"] == wc][metric].dropna()
            mu = vals.mean()
            means.append(mu)
            # 95 % confidence interval
            if len(vals) > 1:
                se = vals.std(ddof=1) / np.sqrt(len(vals))
                ci = se * stats.t.ppf(0.975, len(vals) - 1)
            else:
                ci = 0
            ci95s.append(ci)
            # CV annotation
            cv = vals.std(ddof=1) / mu * 100 if mu > 0 and len(vals) > 1 else 0
            cvs.append(cv)

        colour = COLOURS.get(prov, "#666")
        bars = ax.bar(classes, means, yerr=ci95s, capsize=6,
                      color=colour, alpha=0.8, edgecolor="black", linewidth=0.5)

        # Annotate CV on each bar
        for bar, cv in zip(bars, cvs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"CV={cv:.1f} %", ha="center", va="bottom", fontsize=9)

        ax.set_title(f"{plat}\n{prov}")
        ax.set_xlabel("Workload class")
        ax.set_ylabel(ylabel)

    title_map = {
        "mjperinf": "Repeatability: Energy per Inference per Workload (mean ± 95 % CI)",
        "usperinf": "Repeatability: Inference Time per Workload (mean ± 95 % CI)",
    }
    fig.suptitle(title_map.get(metric, f"Repeatability: {ylabel}"), fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    
    filename_map = {
        "mjperinf": "repeatability_mjperinf_bars.png",
        "usperinf": "repeatability_time_bars.png",
    }
    out = PLOTS_DIR / filename_map.get(metric, f"repeatability_{metric}_bars.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Plot → {out}")

    # ── Also produce per-metric detailed plot ─────────────────────────
    metrics = ["mjperinf", "usperinf"]
    labels = {
        "mjperinf": "Energy per inference (mJ)",
        "usperinf": "Inference time (μs)",
    }

    if include_detail:
        for plat_prov, grp in df.groupby(["platform", "provider"]):
            plat, prov = plat_prov
            fig, axes_m = plt.subplots(1, len(metrics), figsize=(10, 5), squeeze=False)
            axes_m = axes_m.flatten()
            for ax, m in zip(axes_m, metrics):
                classes = sorted(grp["workload_class"].unique(),
                                 key=lambda x: {"small": 0, "medium": 1, "heavy": 2}.get(x, 3))
                means_m, ci_m = [], []
                for wc in classes:
                    vals = grp[grp["workload_class"] == wc][m].dropna()
                    means_m.append(vals.mean())
                    se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0
                    ci_m.append(se * stats.t.ppf(0.975, max(len(vals) - 1, 1)))

                ax.bar(classes, means_m, yerr=ci_m, capsize=6,
                       color=COLOURS.get(prov, "#666"), alpha=0.8,
                       edgecolor="black", linewidth=0.5)
                ax.set_ylabel(labels[m])
                ax.set_xlabel("Workload class")
                ax.set_title(labels[m])

            fig.suptitle(f"Repeatability — {plat} / {prov}", fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fname = f"repeatability_detail_{plat}_{prov}.png"
            fig.savefig(PLOTS_DIR / fname, bbox_inches="tight")
            plt.close(fig)
            print(f"  ✓ Plot → {PLOTS_DIR / fname}")


# ══════════════════════════════════════════════════════════════════════════
#  2.  SENSITIVITY  ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def classify_r2(r2: float) -> str:
    if r2 >= 0.9:
        return "Excellent (≥0.9)"
    elif r2 >= 0.8:
        return "Good (0.8–0.9)"
    elif r2 >= 0.6:
        return "Moderate (0.6–0.8)"
    else:
        return "Poor (<0.6)"


def load_sensitivity(result_dirs: Iterable[Path]) -> pd.DataFrame:
    return _load_csvs(result_dirs, "sensitivity_results.csv")


def analyze_sensitivity(df: pd.DataFrame):
    if df.empty:
        return

    print("\n" + "=" * 70)
    print("  SENSITIVITY  ANALYSIS")
    print("=" * 70)

    r2_rows = []
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    for (plat, prov, ttype), grp in df.groupby(["platform", "provider", "test_type"]):
        print(f"\n  {plat} / {prov} / {ttype}")
        print(f"  {'─' * 50}")

        # Average over reps for each model
        agg = grp.groupby("model").agg(
            mac_count=("mac_count", "first"),
            parameter_value=("parameter_value", "first"),
            mjperinf_mean=("mjperinf", "mean"),
            mjperinf_std=("mjperinf", "std"),
            runtime_mean=("runtime_s", "mean"),
            n_reps=("rep", "count"),
        ).reset_index().sort_values("mac_count")

        if len(agg) < 2:
            print("    ⚠ Fewer than 2 data points — cannot compute R²")
            continue

        # ── R² vs MAC count (linear fit) ─────────────────────────────
        x_mac = agg["mac_count"].values.astype(float)
        y_mjperinf = agg["mjperinf_mean"].values.astype(float)

        slope_mac, intercept_mac, r_mac, p_mac, se_mac = stats.linregress(x_mac, y_mjperinf)
        r2_mac = r_mac ** 2

        # ── R² vs parameter value (linear fit) ───────────────────────
        x_param = agg["parameter_value"].values.astype(float)
        slope_param, intercept_param, r_param, p_param, se_param = stats.linregress(
            x_param, y_mjperinf)
        r2_param = r_param ** 2

        print(f"    R² (vs MAC count)       = {r2_mac:.4f}  [{classify_r2(r2_mac)}]")
        print(f"    R² (vs parameter value)  = {r2_param:.4f}  [{classify_r2(r2_param)}]")
        print(f"    Linear fit (MAC): mJ/inf = {slope_mac:.4e} × MACs + {intercept_mac:.4e}")

        r2_rows.append({
            "platform": plat, "provider": prov, "test_type": ttype,
            "n_models": len(agg), "n_points": len(grp),
            "r2_mac": r2_mac, "r2_mac_class": classify_r2(r2_mac),
            "slope_mac": slope_mac, "intercept_mac": intercept_mac, "p_value_mac": p_mac,
            "r2_param": r2_param, "r2_param_class": classify_r2(r2_param),
            "slope_param": slope_param, "intercept_param": intercept_param,
        })

        # ── Plot ──────────────────────────────────────────────────────
        _plot_sensitivity(plat, prov, ttype, grp, agg,
                          x_mac, y_mjperinf, slope_mac, intercept_mac, r2_mac,
                          x_param, slope_param, intercept_param, r2_param)

    # ── Save R² table ─────────────────────────────────────────────────
    if r2_rows:
        r2_df = pd.DataFrame(r2_rows)
        r2_df.to_csv(TABLES_DIR / "sensitivity_r2.csv", index=False)
        print(f"\n  ✓ Table → {TABLES_DIR / 'sensitivity_r2.csv'}")


def _plot_sensitivity(
    plat, prov, ttype, raw_df, agg_df,
    x_mac, y_mjperinf, slope_mac, intercept_mac, r2_mac,
    x_param, slope_param, intercept_param, r2_param,
):
    """Two-panel plot: mJ/inf vs MAC count + mJ/inf vs parameter value."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    colour = COLOURS.get(prov, "#666")

    # ── Panel 1: mJ/inf vs MAC count ─────────────────────────────────
    # Scatter individual reps
    ax1.scatter(raw_df["mac_count"], raw_df["mjperinf"],
                alpha=0.3, s=20, color=colour, label="Individual reps")
    # Mean ± std
    ax1.errorbar(agg_df["mac_count"], agg_df["mjperinf_mean"],
                 yerr=agg_df["mjperinf_std"].fillna(0),
                 fmt="o", color=colour, capsize=4, markersize=6,
                 label="Mean ± std")
    # Linear fit line
    x_fit = np.linspace(x_mac.min(), x_mac.max(), 100)
    ax1.plot(x_fit, slope_mac * x_fit + intercept_mac,
             "--", color="red", linewidth=1.5,
             label=f"Linear fit (R²={r2_mac:.3f})")

    ax1.set_xlabel("MAC count")
    ax1.set_ylabel("Energy per inference (mJ)")
    ax1.set_title("mJ/inf vs MAC Count")
    ax1.legend(fontsize=9)
    ax1.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    # ── Panel 2: mJ/inf vs parameter value ────────────────────────────
    pval_label = {
        "conv_input": "Input size (W×H)",
        "conv_channel": "Channel product (Cin×Cout)",
        "fc_params": "Parameter count (In×Out)",
    }.get(ttype, "Parameter value")

    ax2.scatter(raw_df["parameter_value"], raw_df["mjperinf"],
                alpha=0.3, s=20, color=colour, label="Individual reps")
    ax2.errorbar(agg_df["parameter_value"], agg_df["mjperinf_mean"],
                 yerr=agg_df["mjperinf_std"].fillna(0),
                 fmt="o", color=colour, capsize=4, markersize=6,
                 label="Mean ± std")
    x_fit2 = np.linspace(x_param.min(), x_param.max(), 100)
    ax2.plot(x_fit2, slope_param * x_fit2 + intercept_param,
             "--", color="red", linewidth=1.5,
             label=f"Linear fit (R²={r2_param:.3f})")

    ax2.set_xlabel(pval_label)
    ax2.set_ylabel("Energy per inference (mJ)")
    ax2.set_title(f"mJ/inf vs {pval_label}")
    ax2.legend(fontsize=9)
    ax2.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    fig.suptitle(f"Sensitivity — {plat} / {prov} / {ttype}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fname = f"sensitivity_{plat}_{prov}_{ttype}.png"
    fig.savefig(PLOTS_DIR / fname, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Plot → {PLOTS_DIR / fname}")


# ══════════════════════════════════════════════════════════════════════════
#  3.  SUMMARY  DASHBOARD
# ══════════════════════════════════════════════════════════════════════════

def print_summary():
    """Print a concise summary combining both metrics."""
    print("\n" + "═" * 70)
    print("  VALIDATION  SUMMARY")
    print("═" * 70)

    cv_path = TABLES_DIR / "repeatability_cv.csv"
    r2_path = TABLES_DIR / "sensitivity_r2.csv"

    if cv_path.exists():
        cv_df = pd.read_csv(cv_path)
        print("\n  ┌─ Repeatability (CV) ──────────────────────────────────────┐")
        for _, r in cv_df.iterrows():
            mj_cv = r.get("mjperinf_cv_pct", np.nan)
            usperinf_cv = r.get("usperinf_cv_pct", np.nan)
            cls = r.get("mjperinf_class", "N/A")
            cv_str = f"{mj_cv:.1f} %" if not np.isnan(mj_cv) else "N/A"
            us_str = f"{usperinf_cv:.1f} %" if not np.isnan(usperinf_cv) else "N/A"
            print(f"  │ {r['platform']:22s} {r['provider']:6s} {r['workload_class']:8s} "
                  f"│ mJ/inf CV={cv_str:>7s}  Time CV={us_str:>7s}  │ {cls}")
        print("  └──────────────────────────────────────────────────────────┘")
        # Overall verdict
        all_cv = cv_df["mjperinf_cv_pct"].dropna()
        if len(all_cv):
            max_cv = all_cv.max()
            print(f"\n  Max mJ/inf CV across all: {max_cv:.1f} %  →  "
                  f"{classify_cv(max_cv)}")

    if r2_path.exists():
        r2_df = pd.read_csv(r2_path)
        print("\n  ┌─ Sensitivity (R² on mJ/inf) ────────────────────────────┐")
        for _, r in r2_df.iterrows():
            print(f"  │ {r['platform']:22s} {r['provider']:6s} {r['test_type']:14s} "
                  f"│ R²(MAC)={r['r2_mac']:.3f}  │ {r['r2_mac_class']}")
        print("  └──────────────────────────────────────────────────────────┘")
        # Overall verdict
        min_r2 = r2_df["r2_mac"].min()
        print(f"\n  Min R² across all: {min_r2:.3f}  →  {classify_r2(min_r2)}")

    print()


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Validation metrics & plots for repeatability and sensitivity",
    )
    parser.add_argument(
        "--only", choices=["repeat", "sensitivity"],
        help="Run only one analysis type",
    )
    parser.add_argument(
        "--perfetto-dir", action="append", default=[],
        help="Perfetto results directory to analyze. Repeat to include multiple directories.",
    )
    parser.add_argument(
        "--codecarbon-dir", action="append", default=[],
        help="CodeCarbon results directory to analyze. Repeat to include multiple directories.",
    )
    parser.add_argument(
        "--batterystats-dir", action="append", default=[],
        help="Batterystats results directory to analyze. Repeat to include multiple directories.",
    )
    parser.add_argument(
        "--plots-dir",
        help="Directory for generated plots (default: validation/plots)",
    )
    parser.add_argument(
        "--tables-dir",
        help="Directory for generated tables (default: validation/tables)",
    )
    args = parser.parse_args()

    global PLOTS_DIR, TABLES_DIR
    if args.plots_dir:
        PLOTS_DIR = Path(args.plots_dir).expanduser().resolve()
    if args.tables_dir:
        TABLES_DIR = Path(args.tables_dir).expanduser().resolve()

    custom_inputs_requested = bool(args.perfetto_dir or args.codecarbon_dir or args.batterystats_dir)
    if custom_inputs_requested:
        perfetto_dirs = [Path(p).expanduser().resolve() for p in args.perfetto_dir]
        codecarbon_dirs = [Path(p).expanduser().resolve() for p in args.codecarbon_dir]
        batterystats_dirs = [Path(p).expanduser().resolve() for p in args.batterystats_dir]
    else:
        perfetto_dirs = [DEFAULT_PERFETTO_DIR]
        codecarbon_dirs = [DEFAULT_CODECARBON_DIR]
        batterystats_dirs = [DEFAULT_BATTERYSTATS_DIR]
    result_dirs = [*perfetto_dirs, *codecarbon_dirs, *batterystats_dirs]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if args.only != "sensitivity":
        df_rep = load_repeatability(result_dirs)
        analyze_repeatability(df_rep)

    if args.only != "repeat":
        df_sen = load_sensitivity(result_dirs)
        analyze_sensitivity(df_sen)

    print_summary()


if __name__ == "__main__":
    main()
