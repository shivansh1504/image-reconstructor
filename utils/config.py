"""Tiny YAML config loader with attribute-style access."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


class Config(dict):
    """Dict that exposes nested keys as attributes."""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Config(v) if isinstance(v, dict) else v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _to_config(raw)


def _to_config(d: Any) -> Any:
    if isinstance(d, dict):
        return Config({k: _to_config(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_config(x) for x in d]
    return d


def merge_overrides(cfg: Config, overrides: Dict[str, Any]) -> Config:
    """Apply dotted overrides like {"train.epochs": 50}."""
    for key, val in overrides.items():
        parts = key.split(".")
        cur: Any = cfg
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = val
    return cfg
