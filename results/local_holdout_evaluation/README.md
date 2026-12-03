# Local model evaluation

This evaluation uses the 2,160 self-collected feature images and no public images.
The six latest full-data checkpoints have already seen every one of those images,
including the old `Test_Clean` folder. Their scores on its 648 images are saved in
`former_test_in_sample/metrics.csv` and describe training-set performance only.

For a separate local evaluation, new copies of the same SVM and CNN pipelines
were fitted using the split in `holdout/split.csv`. The split contains 1,721
training files and 439 test files across all 36 signs. Identical 64-by-64 feature
inputs were grouped before splitting, leaving zero matching input groups across the
split. The BoVW vocabulary was fitted only on the 1,721 training inputs. The test
predictions are scored against original, clean labels.

The nominal 0%, 10%, and 20% noise assignments contain 0, 182, and 365 changed
training labels respectively in this split (0%, 10.58%, and 21.21%). The evaluation
copies use the earlier run's fixed configuration, including its 40 CNN epochs,
256 visual words, and SVM C=1.

There are 262 distinct feature-image groups among the 439 test files; the reported
accuracy counts each file. All three signers appear in both partitions, and exact
hashes cannot rule out near-duplicate captures. The CNN epoch count and SVM settings
were selected in the earlier experiment using the full local dataset, including
some images in this split. These scores therefore are not a completely independent
estimate of a newly selected pipeline or performance on new signers.

`holdout/metrics.csv` contains overall accuracy and macro F1, and
`holdout/unique_group_metrics.csv` counts each distinct feature input once.
Per-file predictions, per-class recall, confusion matrices, the split audit,
and fitted evaluation copies are under `holdout/`. The original checkpoints remain under
`../bovw_linear_cnn_training/`.

Run from the repository root with the Python environment used for training:

```text
python -B -u -m src.evaluate_local_holdout --resume
python -B results/local_holdout_evaluation/verify_predictions.py
```

The verifier rehashes the local feature files, checks the split, replays each saved
evaluation model, and compares all predictions and reported accuracies. Its most
recent result is in `verification.json`.
