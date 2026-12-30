# Preprocessing comparison (data-v2)

Both configurations use the same 2,126 deduplicated articles, stratified split
(seed 42), model settings and 426 test articles. Punctuation removal is applied
after deduplication, before the split; this preserves split membership.

| Model | Punctuation | Accuracy | Macro F1 |
|---|---|---:|---:|
| Logistic Regression (C=2) | retained | 0.981221 | 0.980558 |
| Logistic Regression (C=2) | removed | 0.981221 | 0.980558 |
| Naive Bayes (alpha=0.1) | retained | 0.974178 | 0.973005 |
| Naive Bayes (alpha=0.1) | removed | 0.974178 | 0.973005 |
| Bidirectional LSTM (64 units, dropout 0.5, 3 epochs) | retained | 0.720657 | 0.690068 |
| Bidirectional LSTM (64 units, dropout 0.5, 3 epochs) | removed | 0.683099 | 0.635349 |

The classical TF-IDF tokenizer already treats punctuation as a separator,
which explains why its results did not change here. The LSTM's tokenizer is
different and its result changed. Training is short and the test set was used
for comparisons; the reported differences should not be treated as an
unbiased estimate of generalization. The retained-punctuation configuration
is restored as the default. The comparison runs used uncommitted changes to
`src/prepare.py` and `conf/config.yaml`; their MLflow Git commit tag alone does
not capture those changes, so their logged resolved configs and this record
are needed to reproduce them.
