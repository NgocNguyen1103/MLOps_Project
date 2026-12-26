"""Generate metrics, confusion matrix and discriminative-term charts."""
from __future__ import annotations
from pathlib import Path
import hydra, joblib, mlflow
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from omegaconf import DictConfig
from common import ensure_dirs, save_resolved_config, write_json

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.paths.artifacts_dir) / "evaluation" / cfg.model.name; ensure_dirs(out)
    predictions = pd.read_csv(Path(cfg.paths.artifacts_dir) / "train" / cfg.model.name / "predictions.csv")
    labels = sorted(predictions.actual.unique())
    metrics = {"accuracy": float(accuracy_score(predictions.actual, predictions.predicted)), "macro_f1": float(f1_score(predictions.actual, predictions.predicted, average="macro"))}
    write_json(out / "metrics.json", metrics)
    report = classification_report(predictions.actual, predictions.predicted, output_dict=True)
    write_json(out / "classification_report.json", report)
    plt.figure(figsize=(7, 6)); sns.heatmap(confusion_matrix(predictions.actual, predictions.predicted, labels=labels), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()
    # A transparent alternative to a word cloud: highest-weight terms per classifier.
    estimator = joblib.load(Path(cfg.paths.models_dir) / cfg.model.name / "model.joblib")
    vectorizer = joblib.load(Path(cfg.paths.artifacts_dir) / "features" / "vectorizer.joblib")
    if hasattr(estimator, "coef_"):
        weights = estimator.coef_.max(axis=0)
    elif hasattr(estimator, "feature_log_prob_"):
        weights = estimator.feature_log_prob_.max(axis=0)
    else:
        weights = None
    if weights is not None:
        terms = vectorizer.get_feature_names_out()
        top = weights.argsort()[-20:]; plt.figure(figsize=(10, 5)); plt.barh(terms[top], weights[top]); plt.tight_layout(); plt.savefig(out / "top_terms.png", dpi=150); plt.close()
    save_resolved_config(cfg, out, "evaluate_config.yaml")
    try:
        mlflow.set_tracking_uri(str(cfg.mlflow.tracking_uri)); mlflow.set_experiment(str(cfg.mlflow.experiment_name))
        with mlflow.start_run(run_name=f"evaluate-{cfg.model.name}"):
            mlflow.log_metrics(metrics); mlflow.log_artifacts(str(out))
    except Exception as exc: print(f"MLflow evaluation logging skipped: {exc}")

if __name__ == "__main__": main()
