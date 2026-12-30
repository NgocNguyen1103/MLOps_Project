"""Train a configured classical estimator and record a fully traceable MLflow run."""
from __future__ import annotations
from pathlib import Path
import hydra, joblib, mlflow
import pandas as pd
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from omegaconf import DictConfig, OmegaConf
from common import configure_mlflow, data_hash, ensure_dirs, git_commit, save_resolved_config, save_training_plots, write_json

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.model.kind not in {"logistic_regression", "multinomial_nb"}:
        raise ValueError("The LSTM is optional and intentionally outside the inexpensive DVC foreach pipeline.")
    feature_dir = Path(cfg.paths.artifacts_dir) / "features"; model_dir = Path(cfg.paths.models_dir) / cfg.model.name
    artifact_dir = Path(cfg.paths.artifacts_dir) / "train" / cfg.model.name; ensure_dirs(model_dir, artifact_dir)
    x_train, x_test = load_npz(feature_dir / "x_train.npz"), load_npz(feature_dir / "x_test.npz")
    y_train = pd.read_csv(feature_dir / "y_train.csv").category; y_test = pd.read_csv(feature_dir / "y_test.csv").category
    if cfg.model.kind == "logistic_regression":
        estimator = LogisticRegression(C=cfg.model.C, max_iter=cfg.model.max_iter, class_weight=cfg.model.class_weight,
                                       random_state=cfg.project.seed)
    else: estimator = MultinomialNB(alpha=cfg.model.alpha, fit_prior=cfg.model.fit_prior)
    configure_mlflow(cfg)
    with mlflow.start_run(run_name=cfg.model.name):
        mlflow.set_tags({"git_commit": git_commit(), "data_hash": data_hash(cfg.paths.raw_data), "model": cfg.model.name})
        mlflow.log_params({f"model.{k}": str(v) for k, v in OmegaConf.to_container(cfg.model, resolve=True).items()})
        estimator.fit(x_train, y_train); predicted = estimator.predict(x_test)
        scores = {"accuracy": float(accuracy_score(y_test, predicted)), "macro_f1": float(f1_score(y_test, predicted, average="macro"))}
        mlflow.log_metrics(scores)
        joblib.dump(estimator, model_dir / "model.joblib")
        pd.DataFrame({"actual": y_test, "predicted": predicted}).to_csv(artifact_dir / "predictions.csv", index=False)
        write_json(artifact_dir / "train_metrics.json", scores)
        save_resolved_config(cfg, artifact_dir, "train_config.yaml")
        train_text = pd.read_csv(Path(cfg.paths.processed_dir) / "train.csv").text
        save_training_plots(y_test, predicted, train_text, artifact_dir, cfg)
        mlflow.log_artifacts(str(artifact_dir)); mlflow.log_artifact(str(model_dir / "model.joblib"), "model")
    print(scores)

if __name__ == "__main__": main()
