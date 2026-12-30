"""Network-free tests; skipped if the optional BERT dependencies are absent."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train_bert import TextDataset, evaluate  # noqa: E402


def test_text_dataset_preserves_labels():
    def tokenizer(texts, **kwargs):
        assert kwargs['truncation'] is True
        return {'input_ids': [[1, 2], [3, 4]], 'attention_mask': [[1, 1], [1, 1]]}
    dataset = TextDataset(pd.Series(['one', 'two']), [0, 1], tokenizer, 2)
    assert len(dataset) == 2
    assert dataset[1]['labels'].item() == 1
    assert dataset[0]['input_ids'].tolist() == [1, 2]


def test_evaluate_computes_metrics_on_cpu():
    class StubModel:
        def eval(self): return self
        def __call__(self, **batch):
            labels = batch['labels']
            logits = torch.nn.functional.one_hot(labels, num_classes=2).float()
            return SimpleNamespace(loss=torch.tensor(0.25), logits=logits)
    samples = [{'input_ids': torch.tensor([1]), 'labels': torch.tensor(i)} for i in [0, 1]]
    scores, actual, predicted = evaluate(StubModel(), DataLoader(samples, batch_size=2), torch.device('cpu'), False)
    assert scores == {'loss': 0.25, 'accuracy': 1.0, 'macro_f1': 1.0}
    assert actual.tolist() == predicted.tolist() == [0, 1]
