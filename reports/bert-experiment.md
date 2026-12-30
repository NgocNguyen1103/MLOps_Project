# BERT experiment

- MLflow experiment: `bbc-document-classification`
- MLflow run: `c263644909e541478a79db3a87d19e2e` (FINISHED)
- Model: `google-bert/bert-base-uncased`, revision `86b5e0934494bd15c9632b12f734a8a67f723594`
- Data: version 2, raw DVC MD5 `ebef0b9ab8d41ef44a02487cb5d82418`
- Split: 1,445 fit, 255 validation, 426 test articles, seed 42
- Training: 2 epochs, max length 128, batch size 2, gradient accumulation 8, learning rate 2e-5, AdamW, mixed precision, RTX 2050
- Validation macro F1: epoch 1 = 0.9768917749; epoch 2 = 0.9809367850; selected epoch 2
- Test accuracy: 0.9859154930 (420/426)
- Test macro F1: 0.9856507762
- Test errors: business → entertainment 1; business → tech 1; politics → business 1; tech → business 3
- Measured MLflow run duration: 141.1 seconds, excluding initial dependency installation and pretrained-model download

The run records commit `0f0b7f60302792fd27c42449d1a2514502f76141` with `git_worktree_dirty=true`: the BERT implementation was not committed when the run started. The exact training script and common helper, their SHA-256 hashes, resolved config, data pointers, and processed train/test hashes were logged in MLflow. The held-out test set has been inspected repeatedly in this project, so test metrics are exploratory, not an unbiased estimate after model selection.
