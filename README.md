# BBC news classification

This project classifies BBC articles into five topics using TF-IDF with Logistic
Regression and Naive Bayes, and a bidirectional LSTM. Hydra manages settings,
DVC tracks data and pipeline outputs, and MLflow records experiments.

## Rebuild the project

You need Git, Python 3.10 and the separately supplied DVC remote folder. Unzip
the remote folder outside the repository.

### 1. Clone and install

```bash
git clone <repository-url>
cd <repository-directory>
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Choose MLflow tracking

Use local tracking files (no server needed):

```bash
unset MLFLOW_TRACKING_URI
```

Alternatively, start a server in a separate terminal and set the tracking URI
in your project terminal:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root "$PWD/mlartifacts" --host 127.0.0.1 --port 5000
# In the project terminal:
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

### 3. Restore the data

Configure the unzipped DVC remote using its actual absolute path:

```bash
dvc remote add --local -d local /absolute/path/to/dvc-remote
dvc pull
```

To download the cache for both tagged data versions as well, use
`dvc fetch --all-commits`.

### 4. Rebuild the models

```bash
dvc repro
```

DVC can reuse unchanged cached outputs. To execute every stage and record new
MLflow runs, use `dvc repro --force`.

## View results

```bash
dvc metrics show
dvc dag
mlflow ui --backend-store-uri ./mlruns
```

Open <http://127.0.0.1:5000> and select `bbc-document-classification`.
MLflow uses local files by default; no server is required for training. To use
a separate tracking server, set `MLFLOW_TRACKING_URI` before running the pipeline.

## Change a configuration

Settings are in `conf/`. For example:

```bash
python src/train.py --multirun model=logreg model.C=0.5,1,2
python src/train.py --multirun model=naive_bayes model.alpha=0.1,0.5,1
python src/train_lstm.py model=lstm model.units=64
```

Direct training commands overwrite the corresponding local model outputs. Run
`dvc repro` afterward to restore the pipeline's configured outputs.

## Data versions

The dataset is not stored in Git. Its DVC pointer is
`data/raw/bbc-text.csv.dvc`. The original data is tagged `data-v1`; the
version with duplicate texts removed is tagged `data-v2`. To inspect version 1,
first save your work and run:

```bash
git checkout data-v1
# The original tag used an older ignore rule that prevents DVC checkout.
git show main:.gitignore > .gitignore
dvc pull data/raw/bbc-text.csv.dvc
dvc checkout data/raw/bbc-text.csv.dvc
```

To return to the latest version, run `git switch main` followed by
`dvc checkout data/raw/bbc-text.csv.dvc`. The Git checkout commands change
your working tree; do not run them with unsaved work.

The LSTM adapts `Main_DL.py`; its tokenizer is fitted on training data only.

## Separate BERT experiment

BERT fine-tuning is separate from `dvc repro` because it is more expensive.
Install the optional dependencies and run it after restoring the prepared data:

```bash
pip install -r requirements-bert.txt
python src/train_bert.py model=bert
```

The first run downloads the pinned `google-bert/bert-base-uncased` model.
CUDA is used when available; otherwise the run uses CPU. The checkpoint is
selected by macro F1 on a validation subset of the training data, then
measured on the shared test split. MLflow records the model, tokenizer,
parameters, metrics, plots, code and data provenance. BERT models are not
included in the DVC remote or the default rebuild because of their size and
training cost; rerun the command above to recreate one.
