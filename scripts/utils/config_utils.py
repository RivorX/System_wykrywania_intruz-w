from __future__ import annotations

import json
import os
import sys
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    base = base_dir or PROJECT_ROOT
    if base_dir is None and path.parts[:1] not in (("config",), ("models",)):
        # Bundled files are extracted to a temporary directory on every launch.
        # Mutable state must never live there or depend on the working directory.
        if override := os.environ.get("INTRUSION_DATA_DIR"):
            base = Path(override)
        elif getattr(sys, "frozen", False):
            base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "IntrusionMonitor"
    return (base / path).resolve()


def ensure_dir(path_value: str | Path, base_dir: Path | None = None) -> Path:
    directory = resolve_path(path_value, base_dir=base_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path_value: str | Path, base_dir: Path | None = None) -> dict[str, Any]:
    path = resolve_path(path_value, base_dir=base_dir)
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def _atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def save_yaml(path_value: str | Path, data: dict[str, Any], base_dir: Path | None = None) -> Path:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return _atomic_write(resolve_path(path_value, base_dir), text)


def save_json(path_value: str | Path, data: Any, base_dir: Path | None = None) -> Path:
    return _atomic_write(resolve_path(path_value, base_dir), json.dumps(data, indent=2))


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
