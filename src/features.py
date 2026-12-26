"""Fit TF-IDF on training text only and persist sparse matrices/vectorizer."""
from __future__ import annotations
from pathlib import Path
import hydra, joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from omegaconf import DictConfig
from common import ensure_dirs, save_resolved_config, write_json

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    processed = Path(cfg.paths.processed_dir); out = Path(cfg.paths.artifacts_dir) / "features"; ensure_dirs(out)
    train, test = pd.read_csv(processed / "train.csv"), pd.read_csv(processed / "test.csv")
    vectorizer = TfidfVectorizer(max_features=cfg.tfidf.max_features, ngram_range=tuple(cfg.tfidf.ngram_range),
                                 min_df=cfg.tfidf.min_df, max_df=cfg.tfidf.max_df)
    x_train, x_test = vectorizer.fit_transform(train.text), vectorizer.transform(test.text)
    save_npz(out / "x_train.npz", x_train); save_npz(out / "x_test.npz", x_test)
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    train[["category"]].to_csv(out / "y_train.csv", index=False); test[["category"]].to_csv(out / "y_test.csv", index=False)
    write_json(out / "feature_stats.json", {"vocabulary_size": len(vectorizer.vocabulary_), "train_shape": list(x_train.shape)})
    save_resolved_config(cfg, out, "features_config.yaml")

if __name__ == "__main__": main()
