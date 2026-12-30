"""Shared reproducibility helpers for pipeline stages."""
from __future__ import annotations

import hashlib
import json
import subprocess
from urllib.parse import urlsplit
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


def save_training_plots(actual: Any, predicted: Any, texts: Any, directory: str | Path, cfg: Any) -> None:
    """Save a test confusion matrix and a word cloud of training text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    from wordcloud import WordCloud

    directory = Path(directory)
    ensure_dirs(directory)
    labels = sorted(set(actual) | set(predicted))
    plt.figure(figsize=(7, 6))
    sns.heatmap(confusion_matrix(actual, predicted, labels=labels), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig(directory / "confusion_matrix.png", dpi=150); plt.close()
    cloud = WordCloud(width=cfg.plots.wordcloud_width, height=cfg.plots.wordcloud_height,
                      max_words=cfg.plots.wordcloud_max_words, random_state=cfg.project.seed,
                      background_color="white").generate(" ".join(map(str, texts)))
    cloud.to_file(str(directory / "wordcloud.png"))


def configure_mlflow(cfg: Any) -> str:
    """Use local tracking if a configured HTTP tracking server is unreachable."""
    import mlflow
    import requests

    uri = str(cfg.mlflow.tracking_uri)
    if urlsplit(uri).scheme in {"http", "https"}:
        try:
            response = requests.get(f"{uri.rstrip('/')}/health", timeout=float(cfg.mlflow.health_timeout_seconds))
            if response.status_code >= 500:
                raise requests.ConnectionError(f"health endpoint returned {response.status_code}")
        except (requests.ConnectionError, requests.Timeout) as exc:
            uri = str(cfg.mlflow.fallback_uri)
            print(f"MLflow server unavailable ({exc}); using local tracking: {uri}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(str(cfg.mlflow.experiment_name))
    return uri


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
