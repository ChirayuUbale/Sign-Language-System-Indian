"""Corrected ISL experiment: train ONLY on Label_Noise_Experiments feature PNGs."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from threadpoolctl import threadpool_limits

from . import label_noise_baselines as core
from .feature_image_inputs import feature_array, recipe_signature

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/feature_input_run"
REPRESENTATION = "existing-Label_Noise_Experiments-PNG-red-SURF-green-skeleton-to-64x64x2"


def checked_training_path(relative_path):
    """A hard boundary: the classifiers' inputs must be existing feature images."""
    path = (ROOT / relative_path).resolve()
    if not path.is_relative_to((ROOT / "Label_Noise_Experiments").resolve()):
        raise ValueError(f"Refusing a classifier training image outside Label_Noise_Experiments: {relative_path}")
    if not path.is_file():
        raise ValueError(f"Missing training feature image: {relative_path}")
    return path


def load_training_feature(relative_path, expected_hash):
    path = checked_training_path(relative_path)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"Training feature PNG changed since inspection: {relative_path}")
    return feature_array(payload)


def prepare(output, config):
    inspection = ROOT / "results/inspection"
    catalog = sorted(core.read_csv(inspection / "source_catalog.csv"), key=lambda r: r["sample_id"])
    image_inventory = {r["path"]: r for r in core.read_csv(inspection / "self_image_inventory.csv")}
    if len(catalog) != 2160 or len({r["sample_id"] for r in catalog}) != 2160:
        raise ValueError("Expected all 2,160 inspected self-collected feature identities")
    classes = sorted({r["original_label"] for r in catalog})
    # The previous run's target assignments already resolve duplicate-label conflicts.
    # Reuse those labels only. Never reuse its raw-photo input arrays, HOG vectors, or models.
    previous = {level: {r["sample_id"]: r for r in core.read_csv(ROOT / f"results/manifests/train_noise_{level}.csv")} for level in core.LEVELS}
    source_versions = {level: {r["sample_id"]: r for r in core.read_csv(ROOT / f"Label_Noise_Experiments/train_noise_{level}.csv")} for level in core.LEVELS}
    source_test = {r["sample_id"]: r for r in core.read_csv(ROOT / "Label_Noise_Experiments/test_clean.csv")}
    source_paths = {level: [source_versions[level].get(row["sample_id"], source_test.get(row["sample_id"]))["image_path"] for row in catalog] for level in core.LEVELS}
    cache_path = output / "cache/self_feature_images.npz"
    # Rehash EVERY referenced source feature PNG, including the three noisy copies.
    all_paths = sorted(set(path for paths in source_paths.values() for path in paths))
    source_hashes = {}
    for path in all_paths:
        actual = core.sha256(checked_training_path(path))
        if actual != image_inventory[path]["file_sha256"]:
            raise ValueError(f"Source feature pixels changed: {path}")
        source_hashes[path] = actual
    for index in range(len(catalog)):
        if len({source_hashes[source_paths[level][index]] for level in core.LEVELS}) != 1:
            raise ValueError("Noise versions changed image pixels, not just labels")
    signature = core.digest(dict(paths=source_paths[0], hashes=[source_hashes[p] for p in source_paths[0]], representation=REPRESENTATION))
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            if saved["signature"].item() != signature:
                raise ValueError("Training feature source/configuration changed")
            images = saved["images"]
    else:
        images = np.stack([load_training_feature(path, source_hashes[path]) for path in source_paths[0]])
        core.save_npz(cache_path, images=images, signature=np.array(signature))
    if images.shape != (2160, 64, 64, 2):
        raise ValueError("CNN inputs must contain TWO separate feature channels")
    input_hash = core.digest(images)
    groups = np.array([hashlib.sha256(image.tobytes()).hexdigest() for image in images])
    if len(set(groups)) != 1309:
        raise ValueError("Unexpected duplicate groups in resized feature images")
    clean = np.array([classes.index(r["original_label"]) for r in catalog], dtype=np.int64)
    targets = {}
    noise_summary = []
    for level in core.LEVELS:
        labels = []
        manifests = []
        for index, row in enumerate(catalog):
            prior = previous[level][row["sample_id"]]
            if prior["original_label"] != row["original_label"]:
                raise ValueError("Noise target identity changed")
            labels.append(classes.index(prior["assigned_label"]))
            path = source_paths[level][index]
            manifests.append(dict(sample_id=row["sample_id"], image_path=path, image_file_sha256=source_hashes[path],
                                  original_label=row["original_label"], assigned_label=prior["assigned_label"],
                                  is_noisy=prior["assigned_label"] != row["original_label"], group_sha256=groups[index],
                                  source_csv_assigned_label=(source_versions[level].get(row["sample_id"], source_test.get(row["sample_id"]))["assigned_label"]),
                                  former_split=row["existing_split"], representation="SURF_heatmap+skeleton"))
        targets[level] = np.array(labels, dtype=np.int64)
        for group in set(groups):
            if len(set(targets[level][groups == group])) != 1:
                raise ValueError("Identical feature images carry conflicting noisy targets")
        changed = targets[level] != clean
        if int(changed.sum()) != round(2160 * level / 100):
            raise ValueError("Incorrect full-dataset noise fraction")
        old = np.array([r["existing_split"] == "train" for r in catalog])
        core.write_csv(output / f"manifests/train_noise_{level}.csv", manifests)
        noise_summary.append(dict(noise_level=level, training_files=2160, unique_images=1309,
                                  changed_labels=int(changed.sum()), actual_noise_fraction=float(changed.mean()),
                                  changed_former_1512=int(changed[old].sum()), changed_other_648=int(changed[~old].sum()),
                                  targets_sha256=core.digest(targets[level])))
    mask10 = targets[10] != clean
    if not np.array_equal(targets[10][mask10], targets[20][mask10]):
        raise ValueError("Noise levels are not nested")
    folds = core.build_folds(clean, groups, config["seed"])
    fold_ids = np.empty(len(catalog), dtype=int)
    fold_audit = []
    for fold, (training, held_out) in enumerate(folds):
        fold_ids[held_out] = fold
        fold_audit.append(dict(fold=fold, training_files=len(training), cv_held_out_files=len(held_out),
                               duplicate_group_crossings=len(set(groups[training]) & set(groups[held_out]))))
    core.write_csv(output / "manifests/cv_folds.csv", [dict(sample_id=r["sample_id"], group_sha256=g, cv_fold=int(f)) for r, g, f in zip(catalog, groups, fold_ids)])
    core.write_json(output / "cv_fold_audit.json", fold_audit)
    core.write_csv(output / "noise_summary.csv", noise_summary)
    core.save_npz(output / "manifests/targets.npz", original=clean, groups=groups,
                  **{f"noise_{level}": target for level, target in targets.items()})
    public_source = ROOT / "results/manifests/public_test_files.csv"
    public_path = output / "manifests/public_test_files.csv"
    payload = public_source.read_bytes()
    if public_path.exists() and public_path.read_bytes() != payload:
        raise ValueError("Frozen public file list differs")
    with core.atomic_stream(public_path) as stream:
        stream.write(payload)
    public = core.read_csv(public_path)
    for row in public:
        row["class_index"] = int(row["class_index"])
    shared_indices = sorted({r["class_index"] for r in public})
    if len(public) != 10000 or len(shared_indices) != 35:
        raise ValueError("Incorrect frozen public sample")
    counts = Counter(r["original_label"] for r in public)
    core.write_csv(output / "class_mapping.csv", [dict(class_index=i, class_name=label,
                    training_files=int((clean == i).sum()), public_sample_files=counts[label]) for i, label in enumerate(classes)])
    core.write_json(output / "training_source_audit.json", dict(status="passed", classifier_input_source="Label_Noise_Experiments ONLY",
                    classifier_training_uses_raw_photographs=False, training_images_each_noise_level=2160,
                    unique_image_contents=1309, physical_feature_files_rehashed=len(source_hashes),
                    all_noise_versions_have_identical_pixels=True, original_training_feature_hashes=source_hashes,
                    input_shape=list(images.shape), channel_order=["SURF_heatmap", "MediaPipe_skeleton"],
                    input_array_sha256=input_hash, public_manifest_sha256=core.sha256(public_path)))
    print("FEATURE TRAINING INPUTS VERIFIED: all 2,160 images from Label_Noise_Experiments, two channels; raw-photo inputs rejected", flush=True)
    print("EXACT NOISE " + json.dumps(noise_summary), flush=True)
    return dict(rows=catalog, classes=classes, images=images, input_hash=input_hash, groups=groups,
                y_clean=clean, targets=targets, folds=folds, public_rows=public, shared_indices=shared_indices)


def hog_features(output, name, images, array_hash):
    path = output / "cache" / f"{name}_two_channel_hog.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["input_hash"].item() != array_hash:
                raise ValueError("HOG cache refers to different feature images")
            return saved["features"]
    hog = core.make_hog()
    features = np.stack([np.concatenate([hog.compute(np.ascontiguousarray(image[:, :, c])).ravel() for c in range(2)]) for image in images]).astype(np.float32)
    core.save_npz(path, features=features, input_hash=np.array(array_hash))
    return features


class FeatureCNN(core.SmallCNN):
    def __init__(self, classes):
        super().__init__(classes)
        self.features[0] = nn.Conv2d(2, 16, 3, padding=1, bias=False)


class FeatureDataset(Dataset):
    def __init__(self, images, targets):
        if images.ndim != 4 or images.shape[-1] != 2:
            raise ValueError("Feature CNN requires two independent input channels")
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2)
        self.targets = torch.from_numpy(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index].float().div(255), self.targets[index]


def train_cnns(output, config, data):
    for level in core.LEVELS:
        evidence = core.common_evidence(output, config, data, level)
        final = output / f"models/cnn_noise_{level}.pt"
        if final.exists():
            saved = torch.load(final, map_location="cpu", weights_only=False)
            if saved["evidence"] != evidence or saved["epochs_completed"] != config["epochs"]:
                raise ValueError("Existing CNN does not match feature inputs")
            print(f"FEATURE CNN {level}: completed model reused", flush=True)
            continue
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        generator = torch.Generator().manual_seed(config["seed"])
        model = FeatureCNN(len(data["classes"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        loader = DataLoader(FeatureDataset(data["images"], data["targets"][level]), batch_size=64,
                            shuffle=True, generator=generator, num_workers=0, drop_last=False)
        progress = output / f"models/cnn_noise_{level}_progress.pt"
        history, total_seconds = [], 0.0
        if progress.exists():
            saved = torch.load(progress, map_location="cpu", weights_only=False)
            if saved["evidence"] != evidence:
                raise ValueError("CNN checkpoint source/configuration mismatch")
            model.load_state_dict(saved["state_dict"])
            optimizer.load_state_dict(saved["optimizer"])
            history, total_seconds = saved["history"], saved["training_seconds"]
            torch.set_rng_state(saved["torch_rng"])
            generator.set_state(saved["loader_rng"])
        for epoch in range(len(history), config["epochs"]):
            started = time.perf_counter()
            model.train()
            loss_sum = correct = seen = 0
            for images, targets in loader:
                images = core.augment(images)  # One spatial transform, aligned across BOTH channels.
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                seen += len(targets)
                loss_sum += float(loss.detach()) * len(targets)
                correct += int((logits.detach().argmax(1) == targets).sum())
            assert seen == 2160
            seconds = time.perf_counter() - started
            total_seconds += seconds
            history.append(dict(epoch=epoch+1, training_loss=loss_sum/seen, assigned_training_accuracy=correct/seen,
                                training_files_seen=seen, seconds=seconds))
            core.save_torch(progress, dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                            history=history, training_seconds=total_seconds, evidence=evidence,
                            torch_rng=torch.get_rng_state(), loader_rng=generator.get_state()))
            core.write_csv(output / f"history/cnn_noise_{level}.csv", history)
            print(f"FEATURE CNN {level}% | epoch {epoch+1:02d}/{config['epochs']} | loss={loss_sum/seen:.4f} | assigned-train={correct/seen:.3f} | {seconds:.1f}s", flush=True)
        core.save_torch(final, dict(state_dict=model.state_dict(), evidence=evidence, classes=data["classes"],
                        epochs_completed=len(history), training_seconds=total_seconds, input_channels=2,
                        cnn_settings=core.CNN_SETTINGS, parameter_count=sum(p.numel() for p in model.parameters())))
        core.write_json(output / f"models/cnn_noise_{level}_evidence.json", dict(**evidence, input_channels=2,
                        training_source="Label_Noise_Experiments", epochs_completed=len(history), training_seconds=total_seconds))


def predict_cnn(model, images):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            batch = torch.from_numpy(images[start:start+128]).permute(0, 3, 1, 2).float().div(255)
            result.append(model(batch).argmax(1).numpy())
    return np.concatenate(result)


def public_images(output, data):
    report = json.loads((output / "public_feature_summary.json").read_text())
    recipe, _ = recipe_signature()
    if report["status"] != "complete" or report["recipe_sha256"] != recipe or report["images"] != 10000:
        raise ValueError("Matching public features are not ready")
    if report["public_manifest_sha256"] != core.sha256(output / "manifests/public_test_files.csv"):
        raise ValueError("Public feature list changed")
    path = output / "cache/public_feature_arrays.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["recipe"].item() != recipe:
                raise ValueError("Public feature array cache is stale")
            return saved["images"]
    with sqlite3.connect(output / "cache/public_feature_images.sqlite") as database:
        images = []
        for row in data["public_rows"]:
            record = database.execute("SELECT png, info FROM features WHERE path=?", (row["image_path"],)).fetchone()
            if record is None:
                raise ValueError("Missing public feature image")
            info = json.loads(record[1])
            if hashlib.sha256(record[0]).hexdigest() != info["feature_png_sha256"] or info["source_file_sha256"] != row["file_sha256"]:
                raise ValueError("Corrupt public feature PNG")
            images.append(feature_array(record[0]))
    images = np.stack(images)
    core.save_npz(path, images=images, recipe=np.array(recipe))
    return images


def evaluate(output, config, data):
    if not all((output / f"models/{model}_noise_{level}.{suffix}").exists()
               for level in core.LEVELS for model, suffix in (("svm", "joblib"), ("cnn", "pt"))):
        raise ValueError("All six fits must complete before evaluation")
    images = public_images(output, data)
    input_hash = core.digest(images)
    features = hog_features(output, "public", images, input_hash)
    y = np.array([r["class_index"] for r in data["public_rows"]], dtype=np.int64)
    results = []
    for model_name in ("SVM", "CNN"):
        for level in core.LEVELS:
            stem = f"{model_name.lower()}_noise_{level}"
            model_path = output / f"models/{stem}.{'joblib' if model_name == 'SVM' else 'pt'}"
            if model_name == "SVM":
                saved = core.joblib.load(model_path)
                predicted = core.predict_svm(saved["pipeline"], features)
            else:
                saved = torch.load(model_path, map_location="cpu", weights_only=False)
                model = FeatureCNN(len(data["classes"]))
                model.load_state_dict(saved["state_dict"])
                predicted = predict_cnn(model, images)
            accuracy, f1, matrix, per_class = core.test_metrics(y, predicted, data["shared_indices"], data["classes"])
            core.write_csv(output / f"predictions/{stem}.csv", [dict(image_path=row["image_path"], original_label=row["original_label"],
                            predicted_label=data["classes"][int(p)], correct=int(t == p)) for row, t, p in zip(data["public_rows"], y, predicted)])
            core.write_csv(output / f"per_class/{stem}.csv", per_class)
            core.save_npz(output / f"confusion_matrices/{stem}.npz", counts=matrix, classes=np.array(data["classes"]))
            core.plot_matrix(matrix, data["classes"], output / f"confusion_matrices/{stem}.png",
                             f"Feature-image {model_name}, {level}% noise; public n=10,000")
            core.write_json(output / f"predictions/{stem}_evidence.json", dict(model_sha256=core.sha256(model_path),
                            public_manifest_sha256=core.sha256(output / "manifests/public_test_files.csv"),
                            public_input_sha256=input_hash, predictions_sha256=core.digest(predicted),
                            training_source="Label_Noise_Experiments feature PNGs", raw_photo_classifier_inputs=False))
            results.append(dict(model=model_name, noise_level=level, test_set="public_10000", accuracy=accuracy, macro_f1=f1))
            core.write_csv(output / "results.csv", results, ["model", "noise_level", "test_set", "accuracy", "macro_f1"])
            print(f"FEATURE PUBLIC {model_name} {level}%: accuracy={100*accuracy:.2f}% macro-F1={f1:.4f}", flush=True)
    core.plot_results(output, results)
    write_readme(output, config, data, results)


def write_readme(output, config, data, results=None):
    lines = ["# Corrected ISL experiment: existing heat-map/skeleton training images", "",
             "THIS is the requested feature-image run. The earlier raw-photograph run in the parent directory is superseded and is not the result of this experiment.", "",
             "## Training inputs", "",
             "All classifier training inputs are existing PNGs under Label_Noise_Experiments. A hard path check rejects data/ photographs. "
             "Use all 2,160 logical samples (1,309 unique images): 1,512 images from each noise version plus the 648 Test_Clean images, now used for training as requested. "
             "The original feature pixels and source CSVs are never changed. The input retains two separate channels: SURF heat map and MediaPipe skeleton, resized to 64x64x2. "
             "No RGB photograph or preprocessed appearance channel enters either classifier.", "",
             "Noise labels reuse the previously validated full-2,160, group-consistent targets: 0, 216 and 432 wrong labels, exactly 0%, 10%, 20%. "
             "This changes 0/151/302 labels among the former 1,512 and 0/65/130 among the other 648. "
             "Because original source versions had conflicting labels among identical copies, assigned_label in the new manifests is authoritative; folder names are not targets. "
             "The 10% changed groups and wrong labels are nested in 20%. Only labels are reused from the wrong-input run; its photo arrays, HOG vectors, and model weights are not used.", "",
             "## Public inputs", "",
             "The exact same frozen 10,000 public filenames are used in all six corrected runs; the file list is copied byte-for-byte. "
             "Each public photo is converted with the original hand detector, crop, grayscale/CLAHE/filter/letterbox, landmark overlay, SURF heat-map renderer, and skeleton renderer. "
             "The existing CPU SURF detector reproduces stored maps without requiring unavailable OpenCV nonfree SURF. "
             "Before conversion, 114 source examples covering all three signers and all 36 classes, plus no-hand examples, reproduced all skeletons and preprocessed pixels exactly. "
             "Heat maps match exactly or differ by at most 1/255 on at most 16 of 65,536 pixels, from floating-point rounding. See feature_recipe_validation.json. "
             "Public PNGs are cached losslessly in SQLite; examples are saved in public_feature_examples. Failed hand detections retain a blank skeleton rather than silently dropping test images.", "",
             "Public data never fits a model, scaler, vocabulary, PCA, normalization statistic, or hyperparameter. "
             "MediaPipe is the existing feature-extraction detector; neither classifier uses pretrained weights. "
             "The 355 public copies in data/1 are not classifier training inputs.", "",
             "## Models and evaluation", "",
             "SVM: HOG separately on each feature channel, concatenate to 3,528 dimensions, StandardScaler, RBF SVC. "
             "Choose C={0.1,1,10}, gamma={scale,0.0001,0.001} using five-fold StratifiedGroupKFold on clean training labels; "
             "fit scalers only inside each fold, then keep selected C/gamma fixed across all noise levels. Final models use all 2,160 files.", "",
             f"CNN: two input channels, three 16/32/64 Conv-BatchNorm-ReLU-Pool blocks, 128-unit dense head, dropout 0.35, Adam lr 0.001, weight decay 0.0001, batch size 64, "
             f"exactly {config['epochs']} epochs. Training-only rotations/translations stay aligned across both channels. Seed 42 is paired across noise levels. "
             "No early stopping and no own-test accuracy. All six fits complete before public evaluation.", "",
             "The 35 shared public classes are 1-9 and A-Z; self-only 0 remains a model output. "
             "Predictions into 0 are errors. Macro-F1 averages public-supported classes; confusion matrices include all 36 outputs. "
             "Per-class accuracy means correct/true-class count. Unsupported class 0 has blank accuracy. "
             "All result fractions are in [0,1]. This is a fixed-seed correction using the already-inspected public sample, not a new untouched benchmark.", "",
             "## Rerun from the repository root", "", "```powershell",
             "python -B -m unittest tests.test_feature_image_experiment -v",
             "python -B -u -m src.feature_image_inputs --phase validate",
             "python -B -u -m src.feature_image_experiment --phase prepare --resume",
             "python -B -u -m src.feature_image_inputs --phase public --workers 2",
             "python -B -u -m src.feature_image_experiment --phase train --resume",
             "python -B -u -m src.feature_image_experiment --phase evaluate --resume",
             "python -B -u -m src.feature_image_experiment --phase verify --resume", "```", "",
             "Public conversion and model training may run concurrently; no public evaluation occurs until all model fits complete. "
             "Source/code hashes and cached arrays protect resume; completed CNN epochs are checkpointed. "
             "The feature recipe sources and experiment source are archived under source_code. The installed package versions are recorded in the parent environment.json.", ""]
    if results:
        lines += ["## Corrected public results", "", "| Model | Noise | Accuracy | Macro-F1 |", "| --- | ---: | ---: | ---: |"]
        for row in results:
            lines.append(f"| {row['model']} | {row['noise_level']}% | {100*row['accuracy']:.2f}% | {row['macro_f1']:.4f} |")
        lines.append("")
    lines += ["## Outputs", "",
              "results.csv, noise_summary.csv, class_mapping.csv; manifests/; models/; predictions/; per_class/; confusion_matrices/; plots/; history/; "
              "training_source_audit.json; feature_recipe_validation.json; public_feature_audit.csv; verification.json. "
              "training_source_audit.json lists the original feature file hashes and proves that classifier inputs are under Label_Noise_Experiments.", ""]
    with core.atomic_stream(output / "README.md", "w") as stream:
        stream.write("\n".join(lines))


def verify(output, config, data):
    results = core.read_csv(output / "results.csv")
    if len(results) != 6:
        raise ValueError("Expected six feature-based public results")
    images = public_images(output, data)
    features = hog_features(output, "public", images, core.digest(images))
    probe = np.linspace(0, len(images)-1, 100, dtype=int)
    y = np.array([r["class_index"] for r in data["public_rows"]], dtype=np.int64)
    public_hash = core.sha256(output / "manifests/public_test_files.csv")
    checks = []
    for result in results:
        name, level = result["model"], int(result["noise_level"])
        stem = f"{name.lower()}_noise_{level}"
        prediction_rows = core.read_csv(output / f"predictions/{stem}.csv")
        assert [r["image_path"] for r in prediction_rows] == [r["image_path"] for r in data["public_rows"]]
        predicted = np.array([data["classes"].index(r["predicted_label"]) for r in prediction_rows], dtype=np.int64)
        accuracy, f1, matrix, per_class = core.test_metrics(y, predicted, data["shared_indices"], data["classes"])
        assert abs(accuracy-float(result["accuracy"])) < 1e-12 and abs(f1-float(result["macro_f1"])) < 1e-12
        with np.load(output / f"confusion_matrices/{stem}.npz") as saved:
            assert np.array_equal(matrix, saved["counts"])
        evidence = json.loads((output / f"predictions/{stem}_evidence.json").read_text())
        assert evidence["public_manifest_sha256"] == public_hash and evidence["predictions_sha256"] == core.digest(predicted)
        model_path = output / f"models/{stem}.{'joblib' if name == 'SVM' else 'pt'}"
        assert core.sha256(model_path) == evidence["model_sha256"]
        expected = core.common_evidence(output, config, data, level)
        if name == "SVM":
            saved = core.joblib.load(model_path)
            assert saved["evidence"] == {**expected, **saved["fit"]}
            assert saved["pipeline"]["scaler"].n_samples_seen_ == 2160
            assert saved["pipeline"]["svc"].shape_fit_ == (2160, 3528)
            reproduced = core.predict_svm(saved["pipeline"], features[probe])
        else:
            saved = torch.load(model_path, map_location="cpu", weights_only=False)
            assert saved["evidence"] == expected and saved["input_channels"] == 2 and saved["epochs_completed"] == config["epochs"]
            model = FeatureCNN(36)
            model.load_state_dict(saved["state_dict"])
            reproduced = predict_cnn(model, images[probe])
        assert np.array_equal(reproduced, predicted[probe])
        checks.append(dict(model=name, noise_level=level, metrics_recomputed=True,
                           saved_model_probe_predictions_match=True, public_file_list_matches=True,
                           input_source="Label_Noise_Experiments feature images"))
    source_audit = json.loads((output / "training_source_audit.json").read_text())
    for path, expected in source_audit["original_training_feature_hashes"].items():
        assert core.sha256(checked_training_path(path)) == expected
    assert core.sha256(output / "manifests/public_test_files.csv") == core.sha256(ROOT / "results/manifests/public_test_files.csv")
    report = dict(status="passed", training_files=2160, unique_images=1309, source_feature_files_rehashed=5184,
                  classifier_training_input_source="Label_Noise_Experiments", raw_photos_used_as_classifier_inputs=False,
                  channel_order=["SURF_heatmap", "skeleton"], exact_changed_labels=[0,216,432],
                  public_test_files=10000, public_manifest_sha256=public_hash, public_training=False, checks=checks)
    core.write_json(output / "verification.json", report)
    typed_results = [dict(model=r["model"], noise_level=int(r["noise_level"]), test_set=r["test_set"],
                         accuracy=float(r["accuracy"]), macro_f1=float(r["macro_f1"])) for r in results]
    write_readme(output, config, data, typed_results)
    print("CORRECTED FEATURE EXPERIMENT VERIFICATION PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase", choices=("prepare", "train", "evaluate", "verify"), required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()) or output == (ROOT / "results").resolve():
        parser.error("Use a separate corrected-run folder under results")
    output.mkdir(parents=True, exist_ok=True)
    validation = json.loads((output / "feature_recipe_validation.json").read_text())
    recipe, recipe_sources = recipe_signature()
    if validation["status"] != "passed" or validation["recipe_sha256"] != recipe:
        parser.error("Matching feature generation must pass source validation first")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.use_deterministic_algorithms(True)
    config = dict(schema=1, seed=42, epochs=args.epochs, threads=args.threads, training_representation=REPRESENTATION,
                  classifier_training_folder="Label_Noise_Experiments", input_channels=2, public_sample_size=10000,
                  code_sha256=core.sha256(Path(__file__)), shared_training_helpers_sha256=core.sha256(Path(core.__file__)),
                  feature_recipe_sha256=recipe, svm_grid=core.GRID, hog_per_channel=core.HOG_SETTINGS,
                  cnn=core.CNN_SETTINGS, pretrained=False, public_training=False,
                  label_sources_sha256={str(level):core.sha256(ROOT / f"results/manifests/train_noise_{level}.csv") for level in core.LEVELS})
    config_path = output / "experiment_config.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text()) != config:
            parser.error("Resume requires unchanged code/settings/targets")
    else:
        core.write_json(config_path, config)
        sources = {**recipe_sources, "src/feature_image_experiment.py": core.sha256(Path(__file__)),
                   "src/label_noise_baselines.py": core.sha256(Path(core.__file__))}
        for relative in sources:
            with core.atomic_stream(output / "source_code" / relative, "wb") as stream:
                stream.write((ROOT / relative).read_bytes())
    with threadpool_limits(limits=args.threads):
        data = prepare(output, config)
        if args.phase in ("prepare", "train"):
            write_readme(output, config, data)
        if args.phase == "train":
            features = hog_features(output, "self", data["images"], data["input_hash"])
            core.train_svms(output, config, data, features)
            train_cnns(output, config, data)
        if args.phase == "evaluate":
            evaluate(output, config, data)
        if args.phase == "verify":
            verify(output, config, data)


if __name__ == "__main__":
    main()
