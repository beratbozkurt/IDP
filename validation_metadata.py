#!/usr/bin/env python3
"""Helpers to persist reproducibility metadata for validation runs.

The generated ``run_manifest.json`` files are provenance sidecars: they capture
the config snapshot and run context used to produce a result folder. They are
useful for reproducibility and auditability, but they are not part of the
measurement calculation itself.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def _json_safe(value: Any) -> Any:
    """Recursively normalise Path-like values for JSON output."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_run_manifest(
    output_dir: Path,
    *,
    script_name: str,
    mode: str,
    providers: list[str],
    config_path: Path,
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a machine-readable manifest next to generated validation outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "script": script_name,
        "mode": mode,
        "providers": providers,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_platform": platform.platform(),
        },
        "config_path": str(config_path.resolve()),
        "config_snapshot": _json_safe(config),
    }
    if extra:
        manifest["extra"] = _json_safe(extra)

    path = output_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path
