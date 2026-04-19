#!/usr/bin/env python3
"""
CodeCarbon Validation — Repeatability & Sensitivity on MacBook
==============================================================
Runs ONNX models with CodeCarbon power tracking for:
  • Repeatability: 3 workloads × N reps  → CV analysis
  • Sensitivity:   FC / Conv scaling      → R² analysis

Supports two execution providers:
  • CPUExecutionProvider  (always available)
  • CoreMLExecutionProvider  (Apple Neural Engine / ANE on Apple Silicon)

All timing, repetitions, and model lists are configured in validation_config.yaml.
Outputs standardised CSVs consumed by analyze_validation.py.

Usage:
    # Run both tests with default provider (cpu)
    python codecarbon_validation.py all

    # Repeatability only (CPU)
    python codecarbon_validation.py repeatability --provider cpu

    # Sensitivity only (CoreML / ANE)
    python codecarbon_validation.py sensitivity --provider coreml

    # Both with multiple providers
    python codecarbon_validation.py all --provider cpu coreml

    # Custom repetitions (overrides config)
    python codecarbon_validation.py repeatability --reps 20
"""

import os
import re
import sys
import time
import yaml
import argparse
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import onnxruntime as ort
from codecarbon import EmissionsTracker
from validation_metadata import write_run_manifest

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR
OUTPUT_DIR = SCRIPT_DIR / "codecarbon_results"
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"


def load_config(config_path: Path) -> Dict:
    """Load and resolve the YAML config into usable Python objects."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Resolve repeatability workload paths from the validation-local model bundle.
    rep_workloads = {}
    for wclass, fname in cfg.get("repeatability_workloads", {}).items():
        rep_workloads[wclass] = PROJECT_ROOT / "models" / "zi_t" / fname

    # Resolve sensitivity model lists relative to the validation repo root.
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
        # CodeCarbon
        "measure_power_secs": cfg["codecarbon"]["measure_power_secs"],
        # Models
        "repeatability_workloads":  rep_workloads,
        "sensitivity_conv_input":   _resolve_list("sensitivity_conv_input"),
        "sensitivity_conv_channel": _resolve_list("sensitivity_conv_channel"),
        "sensitivity_fc":           _resolve_list("sensitivity_fc"),
    }


# Global config — loaded in main(), used everywhere
CFG: Dict = {}


# ── Helpers ────────────────────────────────────────────────────────────────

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
        m = re.search(pat, filename)
        if m:
            p[key] = int(m.group(1))
    return p


def compute_mac_count(params: Dict) -> int:
    """Estimate MAC count from parsed model parameters."""
    op = (params.get("op") or "").lower()
    if op in ("conv", "tconv"):
        w = params.get("w") or 1
        h = params.get("h") or 1
        cin = params.get("cin") or 1
        cout = params.get("cout") or 1
        k = 3  # assume kernel_size=3
        return w * h * k * k * cin * cout
    elif op in ("fc", "linear"):
        inf = params.get("inFeat") or params.get("cin") or 1
        outf = params.get("outFeat") or params.get("cout") or 1
        return inf * outf
    else:
        # elementwise ops
        w = params.get("w") or 1
        h = params.get("h") or 1
        c = params.get("cin") or 1
        return w * h * c


def create_dummy_input(session: ort.InferenceSession) -> Dict[str, np.ndarray]:
    """Build random input tensors matching model spec."""
    inputs = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        dtype = np.float32
        if "int" in (inp.type or ""):
            dtype = np.int64
        inputs[inp.name] = np.random.randn(*shape).astype(dtype)
    return inputs


def benchmark_single(
    model_path: Path,
    provider: str,
) -> Optional[Dict]:
    """
    Run one benchmark with 3 phases: warmup → silence → measurement.
    Durations read from CFG (validation_config.yaml).
    Returns dict with energy / throughput metrics.
    """
    warmup_s      = CFG["warmup_s"]
    silence_s     = CFG["silence_s"]
    measurement_s = CFG["measurement_s"]

    providers = []
    if provider == "coreml":
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")  # fallback

    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as e:
        print(f"    ✗ Failed to load {model_path.name}: {e}")
        return None

    dummy = create_dummy_input(sess)

    # Phase 1: Warmup
    t_warmup = time.time()
    while (time.time() - t_warmup) < warmup_s:
        sess.run(None, dummy)

    # Phase 2: Silent period — idle (sleep, no inference)
    if silence_s > 0:
        time.sleep(silence_s)

    # Phase 3: Measurement — tracked with CodeCarbon
    tracker = EmissionsTracker(
        project_name=f"val_{model_path.stem}",
        measure_power_secs=CFG["measure_power_secs"],
        save_to_file=False,
        logging_logger=None,
        log_level="error",
    )

    tracker.start()
    # Let CodeCarbon's background thread collect its first power sample
    # before we start timing.  Without this, rep-1 after cooldown often
    # gets NaN because no sample has been collected yet.
    time.sleep(CFG["measure_power_secs"] + 0.5)

    t0 = time.time()
    n_iter = 0
    inf_times: List[float] = []

    while (time.time() - t0) < measurement_s:
        it0 = time.time()
        sess.run(None, dummy)
        inf_times.append(time.time() - it0)
        n_iter += 1

    t1 = time.time()
    emissions_data = tracker.stop()

    total_s = t1 - t0
    
    # Handle case where no inferences completed
    if n_iter == 0 or len(inf_times) == 0:
        print(f"    ✗ No inferences completed")
        return None
    
    # Compute metrics
    usperinf = np.mean(inf_times) * 1e6
    
    # Extract energy from CodeCarbon's return value
    # Try multiple ways to get energy (CodeCarbon versions differ)
    energy_kwh = None
    if emissions_data is not None:
        # Try as EmissionsData object attributes
        energy_kwh = getattr(emissions_data, "energy_consumed", None)
        if energy_kwh is None:
            energy_kwh = getattr(emissions_data, "energy", None)
    # Fallback to tracker's internal attribute
    if energy_kwh is None:
        energy_obj = getattr(tracker, "_total_energy", None)
        if energy_obj is not None:
            energy_kwh = getattr(energy_obj, "kWh", None)
    
    if energy_kwh is None or np.isnan(energy_kwh):
        print(f"    ✗ Energy tracking failed (returned None or NaN)")
        return None
    
    energy_j = energy_kwh * 3_600_000  # kWh → J
    
    # Energy per inference (millijoules per inference)
    mjperinf = (energy_j / n_iter) * 1000 if n_iter > 0 else 0

    return {
        "runtime_s": total_s,
        "energy_j": energy_j,
        "usperinf": usperinf,
        "mjperinf": mjperinf,
        "num_inferences": n_iter,
        "emissions_kg": emissions_data if emissions_data is not None else 0,
    }


# ── Repeatability ─────────────────────────────────────────────────────────

def run_repeatability(
    providers: List[str],
    reps: int = 15,
):
    """Run workloads × reps × providers.  Write repeatability CSV."""
    out_csv = OUTPUT_DIR / "repeatability_results.csv"
    rows = []
    cooldown = CFG["cooldown_s"]

    for prov in providers:
        for idx, (wclass, mpath) in enumerate(CFG["repeatability_workloads"].items()):
            if not mpath.exists():
                print(f"  ⚠  {mpath.name} not found, skipping")
                continue
            # Cool down between workload classes
            if idx > 0:
                print(f"\n  ── Cooling {cooldown}s between workload classes ──")
                time.sleep(cooldown)
            print(f"\n{'='*60}")
            print(f"  Repeatability — {wclass} — {prov}")
            print(f"  Model: {mpath.name}  |  Reps: {reps}")
            print(f"{'='*60}")

            for r in range(1, reps + 1):
                print(f"  Rep {r}/{reps} ... ", end="", flush=True)
                res = benchmark_single(mpath, prov)
                if res is None:
                    print("FAILED")
                    continue
                print(f"E={res['energy_j']:.4f}J  "
                      f"t={res['runtime_s']:.1f}s  "
                      f"us/inf={res['usperinf']:.1f}  "
                      f"mJ/inf={res['mjperinf']:.3f}")
                rows.append({
                    "platform": "macbook_codecarbon",
                    "provider": prov,
                    "model": mpath.name,
                    "workload_class": wclass,
                    "rep": r,
                    **res,
                })
                
                # Cool-down period between reps to prevent thermal throttling
                if r < reps:
                    print(f"    Cooling for {cooldown}s...", end="", flush=True)
                    time.sleep(cooldown)
                    print(" ready")

    df = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\n✓ Repeatability results → {out_csv}")
    return df


# ── Sensitivity ───────────────────────────────────────────────────────────

def run_sensitivity(
    providers: List[str],
    reps: int = 3,
):
    """Run scaling tests × providers.  Write sensitivity CSV."""
    out_csv = OUTPUT_DIR / "sensitivity_results.csv"
    rows = []
    cooldown = CFG["cooldown_s"]

    tests = {
        "conv_input":  CFG["sensitivity_conv_input"],
        "conv_channel": CFG["sensitivity_conv_channel"],
        "fc_params":   CFG["sensitivity_fc"],
    }

    for prov in providers:
        for tidx, (tname, models) in enumerate(tests.items()):
            if not models:
                print(f"  ⚠  No models for {tname}, skipping")
                continue
            # Cool down between test types
            if tidx > 0:
                print(f"\n  ── Cooling {cooldown}s between test types ──")
                time.sleep(cooldown)
            print(f"\n{'='*60}")
            print(f"  Sensitivity — {tname} — {prov}")
            print(f"  Models: {len(models)}  |  Reps/model: {reps}")
            print(f"{'='*60}")

            for midx, mpath in enumerate(models):
                mpath = Path(mpath)
                if not mpath.exists():
                    print(f"    ⚠ {mpath.name} not found")
                    continue
                params = parse_model_params(mpath.name)
                macs = compute_mac_count(params)

                for r in range(1, reps + 1):
                    print(f"  {mpath.name}  rep {r}/{reps} ... ",
                          end="", flush=True)
                    res = benchmark_single(mpath, prov)
                    if res is None:
                        print("FAILED")
                        continue
                    print(f"E={res['energy_j']:.4f}J  "
                          f"us/inf={res['usperinf']:.1f}  "
                          f"mJ/inf={res['mjperinf']:.3f}")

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
                        "platform": "macbook_codecarbon",
                        "provider": prov,
                        "test_type": tname,
                        "model": mpath.name,
                        "parameter_value": pval,
                        "mac_count": macs,
                        "rep": r,
                        **res,
                    })

                    # Cool-down between reps
                    if r < reps:
                        print(f"    Cooling for {cooldown}s...", end="", flush=True)
                        time.sleep(cooldown)
                        print(" ready")

                # Cool down between models within a test type
                if midx < len(models) - 1:
                    print(f"    ── Cooling {cooldown}s between models ──")
                    time.sleep(cooldown)

    df = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\n✓ Sensitivity results → {out_csv}")
    return df


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    global CFG

    parser = argparse.ArgumentParser(
        description="CodeCarbon validation (MacBook): repeatability & sensitivity",
    )
    parser.add_argument(
        "mode",
        choices=["repeatability", "sensitivity", "all"],
        help="Which validation suite to run",
    )
    parser.add_argument(
        "--provider", nargs="+", default=["cpu"],
        choices=["cpu", "coreml"],
        help="Execution provider(s): cpu, coreml (ANE)",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Path to validation_config.yaml",
    )
    parser.add_argument(
        "--reps", type=int, default=None,
        help="Override repetitions from config",
    )
    args = parser.parse_args()

    # Load config
    if not args.config.exists():
        print(f"✗ Config not found: {args.config}")
        sys.exit(1)
    CFG = load_config(args.config)
    print(f"✓ Config loaded: {args.config.name}")
    print(f"  Timing: {CFG['warmup_s']}s warmup + {CFG['silence_s']}s silence "
          f"+ {CFG['measurement_s']}s measurement + {CFG['cooldown_s']}s cooldown")

    # Check CoreML availability
    if "coreml" in args.provider:
        avail = ort.get_available_providers()
        if "CoreMLExecutionProvider" not in avail:
            print("⚠  CoreMLExecutionProvider not available in this onnxruntime build.")
            print(f"   Available providers: {avail}")
            print("   Install with: pip install onnxruntime-silicon  (Apple Silicon)")
            sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode in ("repeatability", "all"):
        reps = args.reps or CFG["reps_repeatability"]
        run_repeatability(args.provider, reps=reps)
        manifest = write_run_manifest(
            OUTPUT_DIR,
            script_name=Path(__file__).name,
            mode="repeatability",
            providers=args.provider,
            config_path=args.config,
            config=CFG,
            extra={
                "tracker": "CodeCarbon",
                "results_csv": str((OUTPUT_DIR / "repeatability_results.csv").resolve()),
                "reps": reps,
            },
        )
        print(f"✓ Run manifest → {manifest}")

    if args.mode in ("sensitivity", "all"):
        reps = args.reps or CFG["reps_sensitivity"]
        run_sensitivity(args.provider, reps=reps)
        manifest = write_run_manifest(
            OUTPUT_DIR,
            script_name=Path(__file__).name,
            mode="sensitivity",
            providers=args.provider,
            config_path=args.config,
            config=CFG,
            extra={
                "tracker": "CodeCarbon",
                "results_csv": str((OUTPUT_DIR / "sensitivity_results.csv").resolve()),
                "reps": reps,
            },
        )
        print(f"✓ Run manifest → {manifest}")

    print("\n" + "=" * 60)
    print("  Done.  Run  python analyze_validation.py  for metrics & plots.")
    print("=" * 60)


if __name__ == "__main__":
    main()
