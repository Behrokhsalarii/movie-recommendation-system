"""Configuration loading and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Validated application settings loaded from a YAML file."""

    raw: dict[str, Any]
    root: Path = PROJECT_ROOT

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    def path(self, key: str) -> Path:
        """Return a configured path relative to the project root."""
        value = self.raw.get("paths", {}).get(key, key)
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def data_path(self, key: str) -> Path:
        """Return a configured data path relative to the project root."""
        value = self.raw.get("data", {}).get(key, key)
        path = Path(value)
        return path if path.is_absolute() else self.root / path


def load_config(path: str | Path | None = None) -> Settings:
    """Load settings from YAML, defaulting to ``configs/base.yaml``."""
    config_path = Path(path) if path is not None else PROJECT_ROOT / "configs/base.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    return Settings(raw=raw)
