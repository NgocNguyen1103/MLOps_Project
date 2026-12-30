"""Fine-tune a pinned BERT checkpoint outside the default DVC pipeline.

The DVC-prepared train/test split is shared with the other models. A stratified
validation subset is drawn only from training data; the best validation macro F1
selects the checkpoint. The test split is evaluated only after that selection.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

import hydra
import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import configure_mlflow, data_hash, ensure_dirs, git_commit, save_resolved_config, save_training_plots, write_json


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(list(texts.astype(str)), padding='max_length', truncation=True, max_length=max_length)
        self.labels = list(map(int, labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(values[index], dtype=torch.long) for key, values in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def worktree_dirty() -> str:
    try:
        return str(bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())).lower()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def evaluate(model, loader, device, mixed_precision):
    model.eval()
    all_labels, all_predictions = [], []
    total_loss, total_count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast('cuda', enabled=mixed_precision):
                output = model(**batch)
            count = batch['labels'].size(0)
            total_loss += float(output.loss.item()) * count
            total_count += count
            all_labels.extend(batch['labels'].cpu().tolist())
            all_predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
    return {
        'loss': total_loss / total_count,
        'accuracy': float(accuracy_score(all_labels, all_predictions)),
        'macro_f1': float(f1_score(all_labels, all_predictions, average='macro', zero_division=0)),
    }, np.array(all_labels), np.array(all_predictions)


@hydra.main(version_base='1.3', config_path='../conf', config_name='config')
def main(cfg: DictConfig) -> None:
    if cfg.model.kind != 'bert':
        raise ValueError('Use model=bert with src/train_bert.py')
    seed = int(cfg.project.seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if cfg.model.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(str(cfg.model.device))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    mixed_precision = bool(cfg.model.mixed_precision and device.type == 'cuda')
    print(f'BERT device: {device}; mixed precision: {mixed_precision}', flush=True)

    processed = Path(cfg.paths.processed_dir)
    train_path, test_path = processed / 'train.csv', processed / 'test.csv'
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    fit, val = train_test_split(train, test_size=cfg.model.validation_size,
                                random_state=seed, stratify=train.category)
    encoder = LabelEncoder().fit(fit.category)
    labels = list(map(str, encoder.classes_))
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in id2label.items()}
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model.pretrained_model), revision=str(cfg.model.revision))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(cfg.model.pretrained_model), revision=str(cfg.model.revision),
        num_labels=len(labels), id2label=id2label, label2id=label2id).to(device)
    if cfg.model.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    def dataset(frame):
        return TextDataset(frame.text, encoder.transform(frame.category), tokenizer, cfg.model.max_length)
    generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(dataset(fit), batch_size=cfg.model.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(dataset(val), batch_size=cfg.model.batch_size, shuffle=False)
    test_loader = DataLoader(dataset(test), batch_size=cfg.model.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.model.learning_rate,
                                  weight_decay=cfg.model.weight_decay, foreach=cfg.model.optimizer_foreach)
    accumulation = int(cfg.model.gradient_accumulation_steps)
    steps_per_epoch = math.ceil(len(fit_loader) / accumulation)
    total_steps = steps_per_epoch * int(cfg.model.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * cfg.model.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=mixed_precision)
    model_dir = Path(cfg.paths.models_dir) / 'bert'
    out = Path(cfg.paths.artifacts_dir) / 'bert'
    ensure_dirs(model_dir, out)
    configure_mlflow(cfg)

    with mlflow.start_run(run_name='bert-finetune'):
        mlflow.set_tags({'git_commit': git_commit(), 'git_worktree_dirty': worktree_dirty(),
                         'data_hash': data_hash(cfg.paths.raw_data), 'model': 'bert',
                         'train_csv_sha256': sha256(train_path), 'test_csv_sha256': sha256(test_path),
                         'training_script_sha256': sha256(Path(__file__)),
                         'common_script_sha256': sha256(Path(__file__).with_name('common.py')),
                         'device': str(device)})
        mlflow.log_params({f'model.{key}': str(value) for key, value in OmegaConf.to_container(cfg.model, resolve=True).items()})
        mlflow.log_params({'seed': seed, 'fit_rows': len(fit), 'validation_rows': len(val), 'test_rows': len(test),
                           'torch_version': torch.__version__, 'effective_batch_size': int(cfg.model.batch_size) * accumulation})
        save_resolved_config(cfg, out, 'train_config.yaml')
        mlflow.log_artifact(__file__, artifact_path='code')
        mlflow.log_artifact(str(Path(__file__).with_name('common.py')), artifact_path='code')
        for provenance in (Path('src/prepare.py'), Path('dvc.lock'), Path(str(cfg.paths.raw_data) + '.dvc')):
            if provenance.exists():
                mlflow.log_artifact(str(provenance), artifact_path='provenance')
        best_val_f1 = -1.0
        best_epoch = 0
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(int(cfg.model.epochs)):
            model.train()
            running_loss = 0.0
            for index, batch in enumerate(fit_loader):
                batch = {key: value.to(device) for key, value in batch.items()}
                group_start = (index // accumulation) * accumulation
                group_size = min(accumulation, len(fit_loader) - group_start)
                with torch.amp.autocast('cuda', enabled=mixed_precision):
                    loss = model(**batch).loss
                running_loss += float(loss.item())
                scaler.scale(loss / group_size).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(fit_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.model.max_grad_norm))
                    scaler.step(optimizer); scaler.update(); scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (index + 1) % int(cfg.model.log_every_batches) == 0:
                    print(f'Epoch {epoch + 1}/{cfg.model.epochs}: batch {index + 1}/{len(fit_loader)}, loss {running_loss / (index + 1):.4f}', flush=True)
            val_metrics, _, _ = evaluate(model, val_loader, device, mixed_precision)
            mlflow.log_metrics({f'validation_{key}': value for key, value in val_metrics.items()}, step=epoch + 1)
            mlflow.log_metric('training_loss', running_loss / len(fit_loader), step=epoch + 1)
            print(f'Epoch {epoch + 1}: validation {json.dumps(val_metrics)}', flush=True)
            if val_metrics['macro_f1'] > best_val_f1:
                best_val_f1 = val_metrics['macro_f1']; best_epoch = epoch + 1
                model.save_pretrained(model_dir, safe_serialization=True)
                tokenizer.save_pretrained(model_dir)
                joblib.dump(encoder, model_dir / 'labels.joblib')
        mlflow.log_param('best_epoch', best_epoch)
        mlflow.log_metric('best_validation_macro_f1', best_val_f1)
        # Release optimizer states and the previous model before reloading on CUDA.
        del scheduler, optimizer, scaler
        model.to('cpu'); del model
        if device.type == 'cuda': torch.cuda.empty_cache()
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        test_metrics, test_labels, predictions = evaluate(model, test_loader, device, mixed_precision)
        metrics = {'accuracy': test_metrics['accuracy'], 'macro_f1': test_metrics['macro_f1'],
                   'test_loss': test_metrics['loss'], 'best_validation_macro_f1': best_val_f1, 'best_epoch': best_epoch}
        write_json(out / 'metrics.json', metrics)
        mlflow.log_metrics({'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'], 'test_loss': metrics['test_loss']})
        pd.DataFrame({'actual': encoder.inverse_transform(test_labels), 'predicted': encoder.inverse_transform(predictions)}).to_csv(out / 'predictions.csv', index=False)
        save_training_plots(encoder.inverse_transform(test_labels), encoder.inverse_transform(predictions), fit.text, out, cfg)
        mlflow.log_artifacts(str(out)); mlflow.log_artifacts(str(model_dir), 'model')
        print('BERT final test metrics: ' + json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
