"""Shared reproducibility helpers for pipeline stages."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml
from omegaconf import OmegaConf


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_resolved_config(cfg: Any, directory: str | Path, name: str) -> None:
    ensure_dirs(directory)
    Path(directory, name).write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_hash(raw_path: str | Path) -> str:
    """Use DVC's tracked object hash when available; otherwise hash the file."""
    raw_path = Path(raw_path)
    candidates = [raw_path.with_name(raw_path.name + ".dvc"), Path("data/raw.dvc")]
    for pointer in candidates:
        if pointer.exists():
            try:
                data = yaml.safe_load(pointer.read_text())
                return str(data["outs"][0]["md5"])
            except (KeyError, TypeError, yaml.YAMLError):
                pass
    digest = hashlib.md5()
    with raw_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
