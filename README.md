# Reproducible BBC document classification

A Hydra + DVC + MLflow pipeline for classifying BBC articles as `business`,
`entertainment`, `politics`, `sport`, or `tech`.  Logistic Regression and
Multinomial Naive Bayes and a bidirectional LSTM are trained by the pipeline.
The LSTM implementation adapts `Main_DL.py` and uses a validation split from
the training set; its tokenizer is fitted on that split only.

## Clean-machine rebuild

```bash
git clone <repository-url> && cd <repository>
# Use Python 3.10–3.12 (the pinned scientific wheels do not support Python 3.14).
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional server (otherwise MLflow writes locally to ./mlruns):
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
# in another shell if using it: export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
# Configure the unpacked remote before pulling (path is local, not versioned):
dvc remote add --local -d local /absolute/path/to/unpacked-dvc-remote
dvc pull
dvc repro
dvc metrics show
dvc dag
```

The raw CSV is deliberately not committed. Obtain it through the configured
DVC remote (`dvc pull`); its expected path is `data/raw/bbc-text.csv` and its
columns are `category,text`. The initial source used here is the public
[codehax41 BBC Text Classification CSV](https://github.com/codehax41/BBC-Text-Classification),
which contains 2,225 articles. Configure the local remote after cloning (this
is intentionally not versioned):

```bash
dvc remote add --local -d local /absolute/path/outside/repository/bbc-dvc-remote
dvc push
```

To create the initial pointer, place the CSV at that path, then run
`dvc add data/raw/bbc-text.csv`, commit `data/raw/bbc-text.csv.dvc`, and
`dvc push`.  Never commit the CSV itself. Data versions are Git tags such as
`data-v1` and `data-v2`; restore one with `git checkout data-v1 && dvc checkout`.
After removing local data, `dvc pull` restores it from the remote.

## Pipeline and configuration

`validate → prepare → features → train → evaluate` is declared in `dvc.yaml`.
Each stage lists the Python implementation and the Hydra YAML it consumes as
DVC dependencies. Therefore changing `conf/model/logreg.yaml` invalidates only
the LogReg train/evaluate branch, while a TF-IDF change invalidates features
and downstream stages. Each script writes the resolved Hydra configuration
beside its outputs.

Run a single model outside DVC with:

```bash
python src/train.py model=logreg model.C=2
python src/train.py --multirun model=logreg model.C=0.5,1,2
```

For tracked DVC experiments use, for example,
`dvc exp run -S model.logreg.C=2` after exposing the desired parameter in the
selected config, then compare with `dvc exp show`.

Every training run records model settings, accuracy, macro-F1, model artifact,
Git commit and DVC data hash in MLflow. Use these `git_commit` and `data_hash`
tags in the MLflow UI to trace a run back to code/data. If an MLflow server is
unavailable, leave `MLFLOW_TRACKING_URI` unset and local `mlruns` is used.

## Validation and outputs

The validation gate rejects missing/empty text and labels outside the five
allowed classes, saving `artifacts/validation_report.json`. Evaluation produces
metrics, a classification report, confusion matrix, and a top-weighted terms
plot (a reproducible, legible alternative to a word cloud).

## Suggested Git evidence

Use small commits, a feature branch merged by PR, and tags: `data-v1` for the
original pointer, `data-v2` for cleaned/deduplicated data, `baseline`, and
`final`. Commit `dvc.yaml`, `dvc.lock`, configuration, code, and `.dvc` pointer
files; do not commit data, models, caches, or MLflow artifacts.
