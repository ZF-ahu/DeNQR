"""Configuration utilities for DeNQR (eliminates hardcoded local paths)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default_paths.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration with optional DENQR_CONFIG environment override."""
    env_override = os.environ.get("DENQR_CONFIG")
    path = Path(config_path or env_override or DEFAULT_CONFIG_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            "Copy configs/default_paths.yaml and update paths to your local datasets."
        )
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the repository root (or base_dir) unless absolute."""
    p = Path(os.path.expandvars(str(path_value))).expanduser()
    if p.is_absolute():
        return p
    return (base_dir or REPO_ROOT) / p
