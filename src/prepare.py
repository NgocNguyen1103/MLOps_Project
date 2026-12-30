"""Clean text and create deterministic stratified train/test splits."""
from __future__ import annotations
from pathlib import Path
import hydra
import pandas as pd
from sklearn.model_selection import train_test_split
from omegaconf import DictConfig
from common import ensure_dirs, save_resolved_config, write_json

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.paths.processed_dir); ensure_dirs(out)
    frame = pd.read_csv(cfg.paths.raw_data)[["text", "category"]].dropna().copy()
    frame["text"] = frame.text.astype(str).str.strip()
    if cfg.preprocessing.lowercase: frame["text"] = frame.text.str.lower()
    frame = frame[frame.text.str.len() >= cfg.preprocessing.min_text_length]
    if cfg.preprocessing.remove_duplicates: frame = frame.drop_duplicates(subset="text")
    # Keep deduplication and the split stable when comparing punctuation choices.
    if cfg.preprocessing.remove_punctuation:
        frame["text"] = frame.text.str.replace(r"[^\w\s]", " ", regex=True)
    train, test = train_test_split(frame, test_size=cfg.split.test_size, random_state=cfg.project.seed,
                                   stratify=frame.category if cfg.split.stratify else None)
    train.to_csv(out / "train.csv", index=False); test.to_csv(out / "test.csv", index=False)
    write_json(out / "prepare_stats.json", {"train_rows": len(train), "test_rows": len(test), "total_rows": len(frame)})
    save_resolved_config(cfg, out, "prepare_config.yaml")

if __name__ == "__main__": main()
