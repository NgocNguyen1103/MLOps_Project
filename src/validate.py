"""Validate the BBC CSV before preprocessing; non-zero exit stops DVC."""
from __future__ import annotations
import sys
from pathlib import Path
import hydra
import pandas as pd
from omegaconf import DictConfig
from common import write_json, save_resolved_config

LABELS = {"business", "entertainment", "politics", "sport", "tech"}

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    report = Path(cfg.paths.artifacts_dir) / "validation_report.json"
    save_resolved_config(cfg, cfg.paths.artifacts_dir, "validate_config.yaml")
    try:
        frame = pd.read_csv(cfg.paths.raw_data)
        required = {"text", "category"}
        missing = required - set(frame.columns)
        errors = []
        if missing: errors.append(f"missing columns: {sorted(missing)}")
        else:
            if frame[["text", "category"]].isna().any().any(): errors.append("text/category contain missing values")
            if (frame["text"].astype(str).str.strip() == "").any(): errors.append("text contains empty values")
            unknown = sorted(set(frame["category"].dropna()) - LABELS)
            if unknown: errors.append(f"unknown labels: {unknown}")
        write_json(report, {"valid": not errors, "rows": len(frame), "errors": errors})
        if errors: raise ValueError("; ".join(errors))
        print(f"Validation passed: {len(frame)} rows")
    except Exception as exc:
        if not report.exists(): write_json(report, {"valid": False, "errors": [str(exc)]})
        print(f"Validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

if __name__ == "__main__": main()
