"""Train the supplied script's bidirectional LSTM on the shared DVC split."""
from pathlib import Path
import json
import hydra
import joblib
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from common import data_hash, ensure_dirs, git_commit, save_resolved_config, write_json

@hydra.main(version_base='1.3', config_path='../conf', config_name='config')
def main(cfg: DictConfig) -> None:
    tf.config.threading.set_intra_op_parallelism_threads(cfg.model.threads)
    tf.config.threading.set_inter_op_parallelism_threads(cfg.model.threads)
    tf.keras.utils.set_random_seed(cfg.project.seed)
    directory = Path(cfg.paths.processed_dir)
    train = pd.read_csv(directory / 'train.csv')
    test = pd.read_csv(directory / 'test.csv')
    fit, val = train_test_split(train, test_size=cfg.model.validation_size, random_state=cfg.project.seed, stratify=train.category)
    encoder = LabelEncoder().fit(fit.category)
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=cfg.model.vocab_size, oov_token='<OOV>')
    tokenizer.fit_on_texts(fit.text.astype(str))
    def sequences(frame):
        return tf.keras.utils.pad_sequences(tokenizer.texts_to_sequences(frame.text.astype(str)), maxlen=cfg.model.sequence_length)
    x_fit, x_val, x_test = sequences(fit), sequences(val), sequences(test)
    y_fit, y_val, y_test = encoder.transform(fit.category), encoder.transform(val.category), encoder.transform(test.category)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(cfg.model.sequence_length,), dtype='int32'),
        tf.keras.layers.Embedding(cfg.model.vocab_size, cfg.model.embedding_dim),
        tf.keras.layers.SpatialDropout1D(cfg.model.dropout),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(cfg.model.units)),
        tf.keras.layers.Dropout(cfg.model.dropout),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(len(encoder.classes_), activation='softmax')])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.model.learning_rate), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model_dir = Path(cfg.paths.models_dir) / 'lstm'; out = Path(cfg.paths.artifacts_dir) / 'lstm'
    ensure_dirs(model_dir, out)
    mlflow.set_tracking_uri(str(cfg.mlflow.tracking_uri)); mlflow.set_experiment(str(cfg.mlflow.experiment_name))
    with mlflow.start_run(run_name='lstm'):
        mlflow.set_tags({'git_commit': git_commit(), 'data_hash': data_hash(cfg.paths.raw_data), 'model': 'lstm'})
        mlflow.log_params({f'model.{k}': str(v) for k, v in OmegaConf.to_container(cfg.model, resolve=True).items()})
        # Explicit datasets avoid unbounded TensorFlow thread pools on constrained hosts.
        options = tf.data.Options(); options.threading.private_threadpool_size = cfg.model.threads
        train_ds = tf.data.Dataset.from_tensor_slices((x_fit, y_fit)).shuffle(len(x_fit), seed=cfg.project.seed).batch(cfg.model.batch_size).with_options(options)
        val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(cfg.model.batch_size).with_options(options)
        model.fit(train_ds, validation_data=val_ds, epochs=cfg.model.epochs, verbose=2)
        test_ds = tf.data.Dataset.from_tensor_slices(x_test).batch(cfg.model.batch_size).with_options(options)
        predictions = model.predict(test_ds, verbose=0).argmax(axis=1)
        metrics = {'accuracy': float(accuracy_score(y_test, predictions)), 'macro_f1': float(f1_score(y_test, predictions, average='macro'))}
        write_json(out / 'metrics.json', metrics); mlflow.log_metrics(metrics)
        pd.DataFrame({'actual': encoder.inverse_transform(y_test), 'predicted': encoder.inverse_transform(predictions)}).to_csv(out / 'predictions.csv', index=False)
        plt.figure(figsize=(7, 6)); sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt='d', cmap='Blues', xticklabels=encoder.classes_, yticklabels=encoder.classes_); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.tight_layout(); plt.savefig(out / 'confusion_matrix.png', dpi=150); plt.close()
        model.save(model_dir / 'model.keras')
        (model_dir / 'tokenizer.json').write_text(tokenizer.to_json(), encoding='utf-8')
        joblib.dump(encoder, model_dir / 'labels.joblib')
        save_resolved_config(cfg, out, 'train_config.yaml')
        mlflow.log_artifacts(str(model_dir), 'model'); mlflow.log_artifacts(str(out))
    print(json.dumps(metrics))

if __name__ == '__main__': main()
