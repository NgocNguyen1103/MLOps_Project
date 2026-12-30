# LSTM Hydra multirun

Command: `python src/train_lstm.py --multirun model=lstm model.units=32,64 model.dropout=0.3,0.5 model.epochs=3`

| Units | Dropout | Final validation accuracy | Test accuracy | Test macro F1 |
|---:|---:|---:|---:|---:|
| 32 | 0.3 | 0.6314 | 0.631455 | 0.559502 |
| 32 | 0.5 | 0.5843 | 0.617371 | 0.507979 |
| 64 | 0.3 | 0.8078 | 0.791080 | 0.779680 |
| 64 | 0.5 | 0.6902 | 0.720657 | 0.690068 |

The 64-unit, 0.3-dropout configuration was selected using final validation
accuracy. The validation subset comes from the training split. All four test
metrics were also logged during this exploratory sweep, so the test set has
been repeatedly inspected and these test estimates should be interpreted with
caution. The raw training output is recorded in `lstm-sweep.txt`.
