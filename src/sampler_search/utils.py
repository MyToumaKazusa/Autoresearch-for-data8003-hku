"""Shared utilities: filesystem, timestamps, seeding, and JSONL logging."""

from __future__ import annotations

import json

import random

from datetime import datetime

from pathlib import Path

import numpy as np

def ensure_dir(path: Path) -> Path:
    """Ensure a directory exists; create it if missing."""
    path.mkdir(parents=True, exist_ok=True)
    return path

def now_tag() -> str:
    """Generate a timestamp tag for filenames and directories."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def set_seed(seed: int) -> None:
    """Set random seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)

def append_jsonl(file_path: Path, record: dict) -> None:
    """Append one record to a JSONL file for trial-by-trial logging."""
    ensure_dir(file_path.parent)
    with file_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
