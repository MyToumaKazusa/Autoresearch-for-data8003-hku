"""YAML configuration loading with budget-specific overrides."""

from __future__ import annotations

from pathlib import Path

from copy import deepcopy

import yaml

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge dictionaries where override values take precedence."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged

def load_yaml(path: Path) -> dict:
    """Load a YAML file and return a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}

def load_config(project_root: Path, budget_name: str) -> dict:
    """Load default config and overlay budget-specific config."""
    default_path = project_root / "configs" / "default.yaml"
    budget_path = project_root / "configs" / "budgets" / f"{budget_name}.yaml"

    default_cfg = load_yaml(default_path)
    budget_cfg = load_yaml(budget_path)

    merged_cfg = _deep_merge(default_cfg, budget_cfg)
    merged_cfg["_project_root"] = str(project_root)
    return merged_cfg
