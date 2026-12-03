# Indian-Sign-Language-System

Indian Sign Language recognition for A-Z and 0-9 using SURF features, a BoVW + linear SVM, and a two-channel CNN. Training-label noise is compared at 0%, 10%, and 20%.

## Project files

| Path | Purpose |
| --- | --- |
| `data/` | Original photographs organized by signer and sign. |
| `Download data/` | Public dataset used for separate evaluation. |
| `Preprocessed_Data_Final/` | Preprocessed photographs, hand landmarks, and preprocessing records. |
| `Feature_Inputs/` | SURF heat maps, skeleton images, and exported feature arrays. |
| `Label_Noise_Experiments/` | Combined feature images, original split CSVs, assigned labels, and noise metadata. |
| `src/` | Collection, preprocessing, feature generation, training, and evaluation code. |
| `results/` | Saved models, vocabularies, manifests, feature caches, predictions, reports, and verification records. |
| `.svm_dependencies/` | Locally installed Mahotas SURF provider. Its package files are needed for imports. |
| `requirements*.txt` | Dependency specifications for the project, CNN, SURF provider, and optional UI. |

The primary trained models are in `results/bovw_linear_cnn_training/models/`:

- `bovw_linear_svm_noise_0.joblib`, `bovw_linear_svm_noise_10.joblib`, and `bovw_linear_svm_noise_20.joblib`
- `bovw_vocabulary.joblib`
- `cnn_noise_0.pt`, `cnn_noise_10.pt`, and `cnn_noise_20.pt`

Their exact full-training manifests are in `results/bovw_linear_cnn_training/manifests/`. These use all 2,160 self-collected samples and differ from the original 1,512-training/648-test split under `Label_Noise_Experiments/`. Keep each run's manifests with its models.

The results folder retains the completed primary training run and the final local and pose-matched public evaluations. `results/feature_input_run/` now contains only the three input manifests and recipe validation required by the current code. `results/inspection/` retains the source catalogs and public inventory used for verification. See `results/README.md` for the remaining folders.

Classification reports are in `results/model_metrics/`: `model_metrics_report.pdf`, `metrics_summary.csv`, `per_class_metrics.csv`, and confusion-matrix images and CSVs. Rebuild them with `python -B -m src.report_model_metrics`. Training diagnostics, local holdout scores, and pose-matched public scores are labeled separately.

## Use the saved experiment

Run commands from the repository root with an environment containing NumPy, OpenCV, Pillow, MediaPipe, scikit-learn, PyTorch, Matplotlib, joblib, and threadpoolctl. The local Mahotas binaries in this checkout target Python 3.11 on Windows. If the SURF provider must be reinstalled:

```powershell
python -m pip install --target .svm_dependencies --no-deps -r requirements-svm.txt
```

Verify the primary saved models and reproduce their recorded training predictions:

```powershell
python -B -m src.train_label_noise_models --phase verify --resume
```

Resume their existing training configuration:

```powershell
python -B -u -m src.train_label_noise_models --resume
```

These commands require the saved configuration, source code, manifests, and feature caches to match. The report is `results/bovw_linear_cnn_training/training_report.pdf`; metrics are in `training_results.csv`. Those metrics describe in-sample training performance. Separate evaluation artifacts are under `results/local_holdout_evaluation/` and `results/public_pose_matched_432/`.

Recheck the saved pose-matched public evaluation:

```powershell
python -B -m src.verify_public_pose_matched
```

## Prepare data when needed

```powershell
python src/collection.py --signer NewSigner
python src/preprocess_pipeline.py
python src/build_feature_inputs.py
python src/create_labelnnoise.py
python src/features/cnn_inputs.py --export
```

The label-noise generator rebuilds `Label_Noise_Experiments/`; use it when intentionally regenerating that dataset. Combined PNGs store the SURF heat map in red, skeleton in green, and zero in blue. The original exported CNN arrays are 100x100x2; the primary training runner resizes the two feature channels to 64x64x2. Preserve each model's recorded input format.

`src/evaluate_public_pose_matched.py` and `src/evaluate_local_holdout.py` support the final evaluation workflows. `src/prepare_public_test_sample.py` also provides the SURF extraction helpers used in training. Public source photos, combined test inputs, descriptors, and clean test labels are retained for evaluation.

## Optional interface

`streamlit_app.py`, `.streamlit/config.toml`, and `requirements-streamlit.txt` are retained. The app currently imports the absent `src/web_prediction.py` and references absent `SVM_Experiments/` and `CNN_Experiments/` artifacts, so the interface needs those dependencies restored before it can run.

Unit-test scripts, exploratory notebooks, preprocessing contact sheets, obsolete raw-image label-noise and balancing scripts, editor settings, the unused virtual environment, email drafts, Python bytecode caches, and old execution logs have been removed. The results cleanup also removed superseded runs and their models, completed optimizer checkpoints, duplicate source snapshots, exploratory outputs, and optional image exports. Final model weights, vocabularies, labels, feature caches needed for replay, metrics, and reports remain at their existing paths.
