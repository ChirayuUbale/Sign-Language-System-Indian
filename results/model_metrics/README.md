# Model classification metrics

Computed from the saved, previously replayed SVM and CNN predictions at 0%, 10%, and 20% training-label noise.

- `model_metrics_report.pdf`: comparison tables and count/normalized confusion matrices for all 24 model/scope combinations.
- `metrics_summary.csv`: accuracy, macro/weighted/micro precision, recall and F1, balanced accuracy, specificity, MCC, and Cohen's kappa.
- `per_class_metrics.csv`: all 36 signs, precision/recall/F1/specificity, support, predicted support, TP/FP/FN/TN, and averaging flags.
- `confusion_matrices/`: 300-DPI PNGs and numeric CSV matrices. Rows are true labels and columns are predictions, in 0-9 then A-Z order.
- `comparisons/`: four metric comparison charts with exact percentages.
- `provenance.json`: source/model checksums and completed consistency checks.

Rebuild from the repository root with `python -B -m src.report_model_metrics`.

## Metric definitions

Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN); specificity = TN/(TN+FP). Counts use one-vs-rest comparisons for each sign. Undefined divisions are set to zero; per-class flags distinguish missing support or predictions. Macro scores average classes with true examples. Weighted scores use true-class support. Micro scores include all 36 output classes and equal accuracy for single-label classification. The public macro average therefore covers 30 supported signs; predictions into the other six output signs remain errors. F1 is averaged after computing it for each class; it is not computed from averaged precision and recall. CSV scores are fractions, while charts/tables show percentages. Metrics count files, including within-partition duplicates; they are not group-weighted estimates.

## Local holdout evaluation

439 test files; evaluation copies fitted on 1,721 local files. Exact feature groups stay within one split. All three signers occur in both partitions; model settings were selected earlier using the full local dataset.

| Model | Noise | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoVW + linear SVM | 0% | 72.67% | 74.32% | 74.96% | 72.56% |
| BoVW + linear SVM | 10% | 62.64% | 64.90% | 65.99% | 62.47% |
| BoVW + linear SVM | 20% | 60.59% | 64.61% | 62.80% | 60.24% |
| CNN | 0% | 93.17% | 94.09% | 94.43% | 93.72% |
| CNN | 10% | 90.21% | 90.83% | 91.07% | 90.30% |
| CNN | 20% | 87.47% | 87.82% | 88.75% | 87.37% |

## Public pose-matched evaluation

432 public files across 30 signs; primary models fitted on all 2,160 local files. Selection used landmark similarity; these scores describe this selected subset, not the entire public dataset.

| Model | Noise | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoVW + linear SVM | 0% | 9.72% | 9.11% | 9.79% | 8.15% |
| BoVW + linear SVM | 10% | 9.26% | 18.77% | 9.32% | 9.50% |
| BoVW + linear SVM | 20% | 6.48% | 13.15% | 6.52% | 6.80% |
| CNN | 0% | 7.41% | 1.37% | 7.62% | 2.26% |
| CNN | 10% | 7.41% | 1.79% | 7.40% | 2.72% |
| CNN | 20% | 7.87% | 4.28% | 7.78% | 5.12% |

## Training diagnostics: original clean labels

2,160 training files; primary full-data models. Predictions are compared with original clean labels. These are in-sample diagnostics, not test accuracy.

| Model | Noise | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoVW + linear SVM | 0% | 100.00% | 100.00% | 100.00% | 100.00% |
| BoVW + linear SVM | 10% | 92.45% | 92.85% | 92.45% | 92.47% |
| BoVW + linear SVM | 20% | 83.61% | 84.15% | 83.61% | 83.62% |
| CNN | 0% | 99.44% | 99.47% | 99.44% | 99.44% |
| CNN | 10% | 96.62% | 96.90% | 96.62% | 96.57% |
| CNN | 20% | 92.55% | 93.14% | 92.55% | 92.54% |

## Training diagnostics: assigned training targets

The same 2,160 training files and primary full-data models. Predictions are compared with the actual assigned targets, including intentionally corrupted labels. These are in-sample diagnostics, not test accuracy.

| Model | Noise | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoVW + linear SVM | 0% | 100.00% | 100.00% | 100.00% | 100.00% |
| BoVW + linear SVM | 10% | 97.50% | 97.49% | 97.54% | 97.48% |
| BoVW + linear SVM | 20% | 95.83% | 95.81% | 95.83% | 95.78% |
| CNN | 0% | 99.44% | 99.47% | 99.44% | 99.44% |
| CNN | 10% | 90.69% | 90.91% | 90.92% | 90.76% |
| CNN | 20% | 79.07% | 79.28% | 79.45% | 79.08% |
