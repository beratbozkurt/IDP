#!/usr/bin/env python3
"""Run focused Perfetto repeatability sweeps for duration and cooldown."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import yaml

from validation_metadata import write_run_manifest


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "validation_config.yaml"
DEFAULT_SWEEP_ROOT = SCRIPT_DIR / "sweep_runs"
PERFETTO_SCRIPT = SCRIPT_DIR / "perfetto_validation.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible Perfetto duration/cooldown sweeps",
    )
    parser.add_argument(
        "mode",
        choices=["warmup", "silence", "duration", "cooldown", "all"],
        help="Which sweep set to run",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Base validation config",
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_SWEEP_ROOT,
        help="Parent directory for generated sweep runs",
    )
    parser.add_argument(
        "--reps", type=int, default=None,
        help="Override repeatability repetitions",
    )
    parser.add_argument(
        "--warmup-values", nargs="+", type=int, default=[6, 10, 14],
        help="Warmup durations in seconds for the warmup sweep",
    )
    parser.add_argument(
        "--silence-values", nargs="+", type=int, default=[0, 3, 6],
        help="Silence durations in seconds for the silence sweep",
    )
    parser.add_argument(
        "--duration-values", nargs="+", type=int, default=[8, 12, 16],
        help="Measurement durations in seconds for the duration sweep",
    )
    parser.add_argument(
        "--cooldown-values", nargs="+", type=int, default=[0, 10, 20],
        help="Cooldown durations in seconds for the cooldown sweep",
    )
    parser.add_argument(
        "--warmup-provider", nargs="+", default=["cpu", "nnapi"],
        choices=["cpu", "nnapi"],
        help="Providers for warmup sweep",
    )
    parser.add_argument(
        "--silence-provider", nargs="+", default=["cpu", "nnapi"],
        choices=["cpu", "nnapi"],
        help="Providers for silence sweep",
    )
    parser.add_argument(
        "--duration-provider", nargs="+", default=["cpu", "nnapi"],
        choices=["cpu", "nnapi"],
        help="Providers for duration sweep",
    )
    parser.add_argument(
        "--cooldown-provider", nargs="+", default=["cpu"],
        choices=["cpu", "nnapi"],
        help="Providers for cooldown sweep",
    )
    parser.add_argument(
        "--warmup-workload", nargs="+", default=["medium", "heavy"],
        choices=["small", "medium", "heavy"],
        help="Workload classes for warmup sweep",
    )
    parser.add_argument(
        "--silence-workload", nargs="+", default=["medium", "heavy"],
        choices=["small", "medium", "heavy"],
        help="Workload classes for silence sweep",
    )
    parser.add_argument(
        "--duration-workload", nargs="+", default=["medium", "heavy"],
        choices=["small", "medium", "heavy"],
        help="Workload classes for duration sweep",
    )
    parser.add_argument(
        "--cooldown-workload", nargs="+", default=["heavy"],
        choices=["small", "medium", "heavy"],
        help="Workload classes for cooldown sweep",
    )
    return parser.parse_args()


def load_base_config(path: Path) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


def write_yaml(path: Path, data: Dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def first_last_drift_pct(grp: pd.DataFrame, metric: str) -> float | None:
    grp = grp.sort_values("rep")
    if len(grp) < 2:
        return None
    window = min(3, len(grp) // 2 if len(grp) >= 4 else 1)
    first = grp.head(window)[metric].mean()
    last = grp.tail(window)[metric].mean()
    if first == 0:
        return None
    return (last - first) / first * 100.0


def summarise_repeatability(csv_path: Path, *, sweep_type: str, run_name: str,
                            warmup_s: int, silence_s: int,
                            measurement_s: int, cooldown_s: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rows = []
    for (provider, workload_class), grp in df.groupby(["provider", "workload_class"]):
        row = {
            "sweep_type": sweep_type,
            "run_name": run_name,
            "provider": provider,
            "workload_class": workload_class,
            "warmup_s": warmup_s,
            "silence_s": silence_s,
            "measurement_s": measurement_s,
            "cooldown_s": cooldown_s,
            "cycle_s": warmup_s + silence_s + measurement_s + cooldown_s,
            "n_reps": int(len(grp)),
            "runtime_s_mean": grp["runtime_s"].mean(),
            "num_inferences_mean": grp["num_inferences"].mean(),
        }
        for metric in ("usperinf", "energy_j", "mjperinf"):
            vals = grp[metric].dropna()
            mean = vals.mean()
            std = vals.std(ddof=1) if len(vals) > 1 else 0.0
            cv = (std / mean * 100.0) if len(vals) > 1 and mean else None
            row[f"{metric}_mean"] = mean
            row[f"{metric}_cv_pct"] = cv
            row[f"{metric}_first_last_drift_pct"] = first_last_drift_pct(grp, metric)
        rows.append(row)
    return pd.DataFrame(rows)


def build_command(config_path: Path, output_dir: Path, providers: Iterable[str],
                  workloads: Iterable[str], reps: int) -> List[str]:
    cmd = [
        sys.executable,
        str(PERFETTO_SCRIPT),
        "repeatability",
        "--config", str(config_path),
        "--output-dir", str(output_dir),
        "--reps", str(reps),
    ]
    if providers:
        cmd.extend(["--provider", *providers])
    if workloads:
        cmd.extend(["--workload", *workloads])
    return cmd


def run_single_variant(*, sweep_root: Path, sweep_type: str, run_name: str,
                       config: Dict, providers: List[str], workloads: List[str],
                       reps: int, base_config_path: Path) -> Dict:
    run_dir = sweep_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config_used.yaml"
    write_yaml(config_path, config)

    cmd = build_command(config_path, run_dir, providers, workloads, reps)
    print(f"\n{'=' * 72}")
    print(f"Running {sweep_type} sweep variant: {run_name}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 72}")
    completed = subprocess.run(cmd, cwd=SCRIPT_DIR)

    results_csv = run_dir / "repeatability_results.csv"
    manifest_extra = {
        "base_config_path": str(base_config_path.resolve()),
        "run_name": run_name,
        "measurement_s": config["timing"]["measurement_s"],
        "cooldown_s": config["timing"]["cooldown_s"],
        "reps": reps,
        "providers": providers,
        "workloads": workloads,
        "command": cmd,
        "returncode": completed.returncode,
        "results_csv": str(results_csv.resolve()) if results_csv.exists() else None,
    }
    write_run_manifest(
        run_dir,
        script_name=Path(__file__).name,
        mode=f"{sweep_type}_sweep_variant",
        providers=providers,
        config_path=config_path,
        config=config,
        extra=manifest_extra,
    )

    summary = None
    if completed.returncode == 0 and results_csv.exists():
        summary = summarise_repeatability(
            results_csv,
            sweep_type=sweep_type,
            run_name=run_name,
            warmup_s=config["timing"]["warmup_s"],
            silence_s=config["timing"]["silence_s"],
            measurement_s=config["timing"]["measurement_s"],
            cooldown_s=config["timing"]["cooldown_s"],
        )
        summary.to_csv(run_dir / "summary.csv", index=False)

    return {
        "run_name": run_name,
        "returncode": completed.returncode,
        "summary": summary,
        "run_dir": run_dir,
        "measurement_s": config["timing"]["measurement_s"],
        "warmup_s": config["timing"]["warmup_s"],
        "silence_s": config["timing"]["silence_s"],
        "cooldown_s": config["timing"]["cooldown_s"],
    }


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise SystemExit(f"Config not found: {args.config}")

    base_cfg = load_base_config(args.config)
    reps = args.reps if args.reps is not None else base_cfg["reps"]["repeatability"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_root = (args.output_root / f"perfetto_{timestamp}").resolve()
    sweep_root.mkdir(parents=True, exist_ok=True)

    print(f"Sweep root: {sweep_root}")
    print(f"Base config: {args.config.resolve()}")
    print(f"Repeatability reps: {reps}")

    results = []

    if args.mode in ("duration", "all"):
        for measurement_s in args.duration_values:
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["timing"]["measurement_s"] = measurement_s
            run_name = (
                f"duration_m{measurement_s:02d}_c{cfg['timing']['cooldown_s']:02d}_"
                f"{'-'.join(args.duration_provider)}_{'-'.join(args.duration_workload)}"
            )
            results.append(run_single_variant(
                sweep_root=sweep_root,
                sweep_type="duration",
                run_name=run_name,
                config=cfg,
                providers=args.duration_provider,
                workloads=args.duration_workload,
                reps=reps,
                base_config_path=args.config,
            ))

    if args.mode in ("warmup", "all"):
        for warmup_s in args.warmup_values:
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["timing"]["warmup_s"] = warmup_s
            run_name = (
                f"warmup_w{warmup_s:02d}_s{cfg['timing']['silence_s']:02d}_"
                f"m{cfg['timing']['measurement_s']:02d}_c{cfg['timing']['cooldown_s']:02d}_"
                f"{'-'.join(args.warmup_provider)}_{'-'.join(args.warmup_workload)}"
            )
            results.append(run_single_variant(
                sweep_root=sweep_root,
                sweep_type="warmup",
                run_name=run_name,
                config=cfg,
                providers=args.warmup_provider,
                workloads=args.warmup_workload,
                reps=reps,
                base_config_path=args.config,
            ))

    if args.mode in ("silence", "all"):
        for silence_s in args.silence_values:
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["timing"]["silence_s"] = silence_s
            run_name = (
                f"silence_w{cfg['timing']['warmup_s']:02d}_s{silence_s:02d}_"
                f"m{cfg['timing']['measurement_s']:02d}_c{cfg['timing']['cooldown_s']:02d}_"
                f"{'-'.join(args.silence_provider)}_{'-'.join(args.silence_workload)}"
            )
            results.append(run_single_variant(
                sweep_root=sweep_root,
                sweep_type="silence",
                run_name=run_name,
                config=cfg,
                providers=args.silence_provider,
                workloads=args.silence_workload,
                reps=reps,
                base_config_path=args.config,
            ))

    if args.mode in ("cooldown", "all"):
        for cooldown_s in args.cooldown_values:
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["timing"]["cooldown_s"] = cooldown_s
            run_name = (
                f"cooldown_m{cfg['timing']['measurement_s']:02d}_c{cooldown_s:02d}_"
                f"{'-'.join(args.cooldown_provider)}_{'-'.join(args.cooldown_workload)}"
            )
            results.append(run_single_variant(
                sweep_root=sweep_root,
                sweep_type="cooldown",
                run_name=run_name,
                config=cfg,
                providers=args.cooldown_provider,
                workloads=args.cooldown_workload,
                reps=reps,
                base_config_path=args.config,
            ))

    summary_frames = [r["summary"] for r in results if r["summary"] is not None and not r["summary"].empty]
    if summary_frames:
        combined = pd.concat(summary_frames, ignore_index=True)
        combined.to_csv(sweep_root / "sweep_summary.csv", index=False)
        print(f"\n✓ Sweep summary → {sweep_root / 'sweep_summary.csv'}")
    else:
        print("\n⚠ No successful sweep summaries were produced.")

    write_run_manifest(
        sweep_root,
        script_name=Path(__file__).name,
        mode=args.mode,
        providers=sorted(set(args.duration_provider + args.cooldown_provider)),
        config_path=args.config,
        config=base_cfg,
        extra={
            "reps": reps,
            "warmup_values": args.warmup_values,
            "silence_values": args.silence_values,
            "duration_values": args.duration_values,
            "cooldown_values": args.cooldown_values,
            "warmup_provider": args.warmup_provider,
            "silence_provider": args.silence_provider,
            "duration_provider": args.duration_provider,
            "cooldown_provider": args.cooldown_provider,
            "warmup_workload": args.warmup_workload,
            "silence_workload": args.silence_workload,
            "duration_workload": args.duration_workload,
            "cooldown_workload": args.cooldown_workload,
            "results": [
                {
                    "run_name": r["run_name"],
                    "returncode": r["returncode"],
                    "warmup_s": r["warmup_s"],
                    "silence_s": r["silence_s"],
                    "measurement_s": r["measurement_s"],
                    "cooldown_s": r["cooldown_s"],
                    "run_dir": str(r["run_dir"]),
                }
                for r in results
            ],
        },
    )

    print(f"✓ Sweep manifest → {sweep_root / 'run_manifest.json'}")
    print("\nNext:")
    print(f"  1. Let the runs finish under {sweep_root}")
    print(f"  2. Inspect {sweep_root / 'sweep_summary.csv'}")
    print("  3. Pick the shortest duration / cooldown with acceptable mjperinf CV and low rep drift")


if __name__ == "__main__":
    main()
