# Retained experiment results

This folder contains the final training run, its local and public evaluations, and their required inputs. Superseded raw-photo and earlier feature-model runs, optional preview exports, source-code copies, exploratory comparisons, and optimizer progress checkpoints have been removed.

| Folder | Why it is retained |
| --- | --- |
| `bovw_linear_cnn_training/` | Three final BoVW + linear SVM models, three final CNN models, vocabulary, exact labels, input caches, training predictions, histories, selection evidence, metrics, plots, and PDF report. |
| `local_holdout_evaluation/` | Six fitted evaluation models and their vocabulary, grouped split, test predictions, metrics, and verification script. These differ from the full-data training models. |
| `public_pose_matched_432/` | Frozen 432-image selection, combined input PNGs, SURF descriptors, predictions, metrics, and verification records for the six primary models. |
| `feature_input_run/` | Only three full-training input manifests and `feature_recipe_validation.json`. Current training and evaluation code requires these exact paths and checksums. |
| `inspection/` | Only `source_catalog.csv`, `self_image_inventory.csv`, and `public_image_inventory.csv`, used to identify and verify source images and labels. |
| `model_metrics/` | Classification report PDF, precision/recall/F1 tables, and count/normalized confusion matrices computed from the verified saved predictions. |

The original datasets and label-noise images remain outside this folder. The two training caches in `bovw_linear_cnn_training/cache/` are read by the saved-model replay and holdout workflows and are retained for that purpose.

Run from the repository root:

```powershell
python -B -m src.train_label_noise_models --phase verify --resume
python -B results/local_holdout_evaluation/verify_predictions.py
python -B -m src.verify_public_pose_matched
python -B -m src.report_model_metrics
```

Training metrics are in-sample diagnostics. Local holdout and pose-matched public scores use different evaluation protocols; each evaluation README records its limits. The public subset was selected by pose similarity and is not a random estimate for the entire public dataset.
