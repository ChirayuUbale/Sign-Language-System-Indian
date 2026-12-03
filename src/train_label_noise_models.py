"""Train SURF-BoVW + linear SVM and CNN on all self-collected label-noise data.

python -B -u -m src.train_label_noise_models --resume
Public test images are never loaded or evaluated by this experiment.
"""

from collections import Counter
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import warnings

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from . import label_noise_baselines as io
from .feature_image_experiment import FeatureDataset, checked_training_path
from .feature_image_inputs import feature_array
from .prepare_public_test_sample import SURF_OPTIONS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/bovw_linear_cnn_training"
CNN = dict(channels=[16, 32, 64, 96], convolutions_per_block=2,
           block_dropout=[0.05, 0.10, 0.15, 0.20], head_units=128, head_dropout=0.4,
           optimizer="AdamW", learning_rate=0.001, weight_decay=0.0005,
           batch_size=64, gradient_clip=5.0, minimum_learning_rate=0.00001,
           rotation_degrees=8.0, translation_fraction=0.04, patience=8)
BOVW = dict(vocabulary_candidates=[128, 256], C_candidates=[0.1, 1.0, 10.0],
            cv_folds=3, descriptor_sample_limit=100000,
            normalization="per-channel L1 -> square root -> concatenate -> L2",
            classifier="LinearSVC", max_iter=20000, tol=0.00001)


def local_surf():
    try:
        import mahotas
    except ModuleNotFoundError:
        sys.path.insert(0, str(ROOT / ".svm_dependencies"))
        import mahotas
    from mahotas.features import surf
    if mahotas.__version__ != "1.4.19":
        raise ValueError("Use Mahotas 1.4.19 to match the prepared descriptor recipe")
    return surf


def packed_descriptors(pairs):
    result = {}
    for channel in range(2):
        offsets = np.r_[0, np.cumsum([len(pair[channel]) for pair in pairs])].astype(np.int64)
        result[f"offsets_{channel}"] = offsets
        result[f"descriptors_{channel}"] = np.concatenate([pair[channel] for pair in pairs], axis=0)
    return result


def unpack_descriptors(archive, count):
    channels = []
    for channel in range(2):
        offsets = archive[f"offsets_{channel}"]
        values = archive[f"descriptors_{channel}"]
        if (offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != len(values)
                or np.any(np.diff(offsets) < 0) or values.ndim != 2 or values.shape[1] != 64
                or not np.isfinite(values).all()):
            raise ValueError("Invalid cached SURF descriptors")
        channels.append([values[offsets[i]:offsets[i + 1]] for i in range(count)])
    return list(zip(*channels))


def prepare_training(output, config):
    sources = {}
    manifests = {}
    for level in io.LEVELS:
        path = ROOT / f"results/feature_input_run/manifests/train_noise_{level}.csv"
        sources[path.relative_to(ROOT).as_posix()] = io.sha256(path)
        manifests[level] = sorted(io.read_csv(path), key=lambda r: r["sample_id"])
    rows = manifests[0]
    classes = sorted({r["original_label"] for r in rows})
    ids = [r["sample_id"] for r in rows]
    if len(rows) != 2160 or len(set(ids)) != 2160 or len(classes) != 36:
        raise ValueError("Expected all 2,160 training identities and 36 signs")
    if set(Counter(r["original_label"] for r in rows).values()) != {60}:
        raise ValueError("Expected 60 source samples per original sign")
    clean = np.array([classes.index(r["original_label"]) for r in rows], dtype=np.int64)
    targets = {}
    image_hashes = {}
    for level, records in manifests.items():
        if [r["sample_id"] for r in records] != ids:
            raise ValueError("Noise levels contain different training identities")
        assigned = []
        for index, row in enumerate(records):
            if row["original_label"] != rows[index]["original_label"]:
                raise ValueError("Original sign changed between noise levels")
            path = checked_training_path(row["image_path"])
            actual = image_hashes.setdefault(row["image_path"], None)
            if actual is None:
                actual = io.sha256(path)
                image_hashes[row["image_path"]] = actual
            if actual != row["image_file_sha256"] or actual != rows[index]["image_file_sha256"]:
                raise ValueError("Training feature image changed or noise modified pixels")
            assigned.append(classes.index(row["assigned_label"]))
        targets[level] = np.array(assigned, dtype=np.int64)
        if np.count_nonzero(targets[level] != clean) != round(2160 * level / 100):
            raise ValueError("Noise level does not have the exact requested number of changed labels")
        io.write_csv(output / f"manifests/train_noise_{level}.csv", records)
    mask = targets[10] != clean
    if not np.array_equal(targets[10][mask], targets[20][mask]):
        raise ValueError("10% noise targets must be nested within 20%")
    signature = io.digest(dict(ids=ids, hashes=[r["image_file_sha256"] for r in rows], surf=SURF_OPTIONS))
    cache = output / "cache/training_features.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["signature"].item() != signature:
                raise ValueError("Cached training feature inputs changed")
            images = saved["images"]
            pairs = unpack_descriptors(saved, len(rows))
    else:
        surf = local_surf()
        images, pairs = [], []
        memo = {}
        for index, row in enumerate(rows, 1):
            key = row["image_file_sha256"]
            if key not in memo:
                payload = checked_training_path(row["image_path"]).read_bytes()
                bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
                small = feature_array(payload)
                pair = tuple(surf.surf(np.ascontiguousarray(bgr[:, :, c]), **SURF_OPTIONS).astype(np.float32)
                             for c in (2, 1))
                memo[key] = (small, pair)
            small, pair = memo[key]
            images.append(small)
            pairs.append(pair)
            if index % 360 == 0:
                print(f"TRAINING FEATURES: {index}/2160 samples; {len(memo)} unique feature images", flush=True)
        images = np.stack(images)
        io.save_npz(cache, signature=np.array(signature), images=images, **packed_descriptors(pairs))
    if images.shape != (2160, 64, 64, 2):
        raise ValueError("CNN must receive two feature channels for every training sample")
    groups = np.array([hashlib.sha256(image.tobytes()).hexdigest() for image in images])
    for level in io.LEVELS:
        for group in np.unique(groups):
            if len(np.unique(targets[level][groups == group])) != 1:
                raise ValueError("Identical image copies have conflicting training targets")
    if not np.array_equal(groups, np.array([r["group_sha256"] for r in rows])):
        raise ValueError("Training duplicate identities changed")
    sources.update(image_hashes)
    io.write_json(output / "source_hashes.json", sources)
    folds = io.build_folds(clean, groups, config["seed"], n_splits=BOVW["cv_folds"])
    pilot_train, pilot_validation = io.build_folds(clean, groups, config["seed"], n_splits=5)[0]
    io.write_csv(output / "manifests/cnn_selection_split.csv", [dict(sample_id=r["sample_id"],
                 group_sha256=g, original_label=r["original_label"],
                 split="validation" if i in set(pilot_validation) else "training")
                 for i, (r, g) in enumerate(zip(rows, groups))])
    fold_ids = np.empty(len(rows), dtype=int)
    for i, (_, validation) in enumerate(folds):
        fold_ids[validation] = i
    io.write_csv(output / "manifests/bovw_cv_folds.csv", [dict(sample_id=r["sample_id"], group_sha256=g,
                 validation_fold=int(f)) for r, g, f in zip(rows, groups, fold_ids)])
    io.save_npz(output / "manifests/targets.npz", sample_ids=np.array(ids), original=clean,
                groups=groups, **{f"noise_{k}": v for k, v in targets.items()})
    io.write_csv(output / "noise_summary.csv", [dict(noise_level=level, training_images=2160,
                 original_images_per_sign=60, unique_feature_images=len(np.unique(groups)),
                 changed_labels=int(np.count_nonzero(targets[level] != clean)), public_images_used=0)
                 for level in io.LEVELS])
    print(f"TRAINING VERIFIED: 2160 samples; 60/original sign; {len(np.unique(groups))} unique feature images; public data unused", flush=True)
    return dict(rows=rows, classes=classes, ids=ids, images=images, pairs=pairs, groups=groups,
                clean=clean, targets=targets, folds=folds, pilot_train=pilot_train,
                pilot_validation=pilot_validation, input_hash=io.digest(images))


def fit_vocabulary(pairs, indices, words, seed):
    """Only explicitly supplied training indices contribute to the codebook."""
    descriptors = np.concatenate([channel for i in indices for channel in pairs[int(i)]], axis=0)
    if len(descriptors) < words:
        raise ValueError("Insufficient local descriptors for vocabulary")
    rng = np.random.default_rng(seed)
    if len(descriptors) > BOVW["descriptor_sample_limit"]:
        descriptors = descriptors[rng.choice(len(descriptors), BOVW["descriptor_sample_limit"], replace=False)]
    vocabulary = MiniBatchKMeans(n_clusters=words, random_state=seed, n_init=3, batch_size=2048,
                                max_iter=100, max_no_improvement=15, reassignment_ratio=0.01)
    vocabulary.fit(descriptors)
    return vocabulary


def encode_bovw(pairs, vocabulary, indices=None):
    indices = np.arange(len(pairs)) if indices is None else indices
    words = vocabulary.n_clusters
    features = np.zeros((len(indices), words * 2), dtype=np.float32)
    for j, index in enumerate(indices):
        for channel, descriptors in enumerate(pairs[int(index)]):
            if len(descriptors):
                histogram = np.bincount(vocabulary.predict(descriptors), minlength=words).astype(np.float32)
                histogram = np.sqrt(histogram / histogram.sum())
                features[j, channel * words:(channel + 1) * words] = histogram
        norm = np.linalg.norm(features[j])
        if norm:
            features[j] /= norm
    return features


def linear_svm(C, seed):
    return LinearSVC(C=C, dual="auto", tol=BOVW["tol"], max_iter=BOVW["max_iter"], random_state=seed)


def fit_linear_svm(features, targets, C, seed):
    model = linear_svm(C, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, targets)
    return model


def select_bovw(output, config, data):
    selection_path = output / "bovw_selection.json"
    if selection_path.is_file():
        return json.loads(selection_path.read_text())
    scores, audits = [], []
    for words in BOVW["vocabulary_candidates"]:
        for fold, (training, validation) in enumerate(data["folds"]):
            started = time.perf_counter()
            vocabulary = fit_vocabulary(data["pairs"], training, words, config["seed"])
            x_train = encode_bovw(data["pairs"], vocabulary, training)
            x_validation = encode_bovw(data["pairs"], vocabulary, validation)
            crossings = len(set(data["groups"][training]) & set(data["groups"][validation]))
            audits.append(dict(words=words, fold=fold, vocabulary_training_samples=len(training),
                               validation_samples=len(validation), duplicate_group_crossings=crossings,
                               vocabulary_training_ids_sha256=io.digest([data["ids"][i] for i in training]),
                               public_samples_used=0))
            for C in BOVW["C_candidates"]:
                model = fit_linear_svm(x_train, data["clean"][training], C, config["seed"])
                predicted = model.predict(x_validation)
                scores.append(dict(words=words, C=C, fold=fold,
                                   accuracy=float(accuracy_score(data["clean"][validation], predicted)),
                                   macro_f1=float(f1_score(data["clean"][validation], predicted, average="macro"))))
            io.write_csv(output / "bovw_cv_scores.csv", scores)
            io.write_json(output / "bovw_cv_audit.json", audits)
            print(f"BoVW CV: {words} words, fold {fold+1}/3; vocabulary fitted on fold training only; {time.perf_counter()-started:.1f}s", flush=True)
    candidates = [dict(words=words, C=C,
                       mean_macro_f1=float(np.mean([r["macro_f1"] for r in scores if r["words"] == words and r["C"] == C])),
                       mean_accuracy=float(np.mean([r["accuracy"] for r in scores if r["words"] == words and r["C"] == C])))
                  for words in BOVW["vocabulary_candidates"] for C in BOVW["C_candidates"]]
    selected = max(candidates, key=lambda r: r["mean_macro_f1"])
    selected.update(selection_source="clean training only; grouped 3-fold CV; fold-specific vocabulary",
                    fixed_across_noise_levels=True, public_samples_used=0)
    io.write_json(selection_path, selected)
    print("BoVW SELECTED " + json.dumps(selected), flush=True)
    return selected


def evidence(output, config, data, level):
    return dict(config_sha256=io.digest(config), training_images=2160,
                unique_feature_images=len(np.unique(data["groups"])), original_images_per_sign=60,
                training_input_sha256=data["input_hash"], training_targets_sha256=io.digest(data["targets"][level]),
                training_manifest_sha256=io.sha256(output / f"manifests/train_noise_{level}.csv"),
                noise_level=level, seed=config["seed"], public_training=False, public_testing=False)


def train_svms(output, config, data, selected):
    vocabulary_path = output / "models/bovw_vocabulary.joblib"
    if vocabulary_path.exists():
        vocabulary = io.joblib.load(vocabulary_path)
    else:
        vocabulary = fit_vocabulary(data["pairs"], np.arange(2160), selected["words"], config["seed"])
        io.save_joblib(vocabulary_path, vocabulary)
    features = encode_bovw(data["pairs"], vocabulary)
    io.save_npz(output / "cache/training_bovw.npz", features=features, sample_ids=np.array(data["ids"]))
    io.write_json(output / "vocabulary_fit.json", dict(source="all 2160 self-collected training samples",
                  vocabulary_size=selected["words"], histogram_dimensions=features.shape[1], descriptor_dimensions=64,
                  training_sample_ids_sha256=io.digest(data["ids"]), training_sample_count=2160,
                  public_samples_used=0, vocabulary_sha256=io.sha256(vocabulary_path)))
    for level in io.LEVELS:
        path = output / f"models/bovw_linear_svm_noise_{level}.joblib"
        expected = evidence(output, config, data, level)
        if path.exists():
            if io.joblib.load(path)["evidence"] != expected:
                raise ValueError("Existing linear SVM has different training evidence")
            continue
        started = time.perf_counter()
        classifier = fit_linear_svm(features, data["targets"][level], selected["C"], config["seed"])
        io.save_joblib(path, dict(classifier=classifier, vocabulary=vocabulary, classes=data["classes"],
                                 surf_options=SURF_OPTIONS, normalization=BOVW["normalization"], evidence=expected))
        io.write_json(output / f"models/bovw_linear_svm_noise_{level}_evidence.json", dict(**expected,
                      C=selected["C"], vocabulary_size=selected["words"], feature_dimensions=features.shape[1],
                      fit_iterations=int(classifier.n_iter_), training_seconds=time.perf_counter()-started,
                      vocabulary_sha256=io.sha256(vocabulary_path), classifier="LinearSVC"))
        print(f"FINAL BoVW + LINEAR SVM {level}%: fitted all 2160 samples", flush=True)
    return features


class NoiseCNN(nn.Module):
    """Eight convolution layers with regularization and a spatial classifier head."""
    def __init__(self, classes=36):
        super().__init__()
        layers = []
        previous = 2
        for channels, dropout in zip(CNN["channels"], CNN["block_dropout"]):
            for _ in range(CNN["convolutions_per_block"]):
                layers.extend([nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                               nn.BatchNorm2d(channels), nn.ReLU(inplace=True)])
                previous = channels
            layers.extend([nn.MaxPool2d(2), nn.Dropout2d(dropout)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(CNN["channels"][-1] * 4 * 4, CNN["head_units"]),
                                  nn.ReLU(inplace=True), nn.Dropout(CNN["head_dropout"]),
                                  nn.Linear(CNN["head_units"], classes))

    def forward(self, images):
        return self.head(self.features(images))


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validation_metrics(model, images, targets):
    model.eval()
    loss_sum = correct = 0
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            batch = torch.from_numpy(images[start:start+128]).permute(0, 3, 1, 2).float().div(255)
            labels = torch.from_numpy(targets[start:start+128])
            logits = model(batch)
            loss_sum += float(nn.functional.cross_entropy(logits, labels, reduction="sum"))
            correct += int((logits.argmax(1) == labels).sum())
    return loss_sum / len(images), correct / len(images)


def run_cnn_epochs(output, config, data, indices, targets, epochs, stem, validation=None):
    seed_training(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = NoiseCNN(len(data["classes"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=CNN["learning_rate"], weight_decay=CNN["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_epochs"],
                                                          eta_min=CNN["minimum_learning_rate"])
    loader = DataLoader(FeatureDataset(data["images"][indices], targets[indices]),
                        batch_size=CNN["batch_size"], shuffle=True, generator=generator,
                        num_workers=0, drop_last=False)
    progress = output / f"checkpoints/{stem}_progress.pt"
    signature = io.digest(dict(config=config, ids=[data["ids"][i] for i in indices],
                               targets=io.digest(targets[indices]), epochs=epochs, pilot=validation is not None))
    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("CNN checkpoint configuration or training targets changed")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        generator.set_state(saved["loader_rng"])
        history = saved["history"]
        best_loss, best_epoch, best_state = saved["best_loss"], saved["best_epoch"], saved["best_state"]
        print(f"CNN RESUME {stem}: {len(history)} completed epochs", flush=True)
    for epoch in range(len(history), epochs):
        if validation is not None and best_epoch and len(history) - best_epoch >= CNN["patience"]:
            break
        started = time.perf_counter()
        model.train()
        loss_sum = correct = seen = 0
        rate = optimizer.param_groups[0]["lr"]
        for images, labels in loader:
            images = io.augment(images)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("CNN produced a nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CNN["gradient_clip"])
            optimizer.step()
            seen += len(labels)
            loss_sum += float(loss.detach()) * len(labels)
            correct += int((logits.detach().argmax(1) == labels).sum())
        if seen != len(indices):
            raise ValueError("CNN epoch skipped training files")
        scheduler.step()
        record = dict(epoch=epoch+1, training_loss=loss_sum/seen, assigned_training_accuracy=correct/seen,
                      training_files_seen=seen, learning_rate=rate, seconds=time.perf_counter()-started)
        if validation is not None:
            val_loss, val_accuracy = validation_metrics(model, data["images"][validation], data["clean"][validation])
            record.update(clean_validation_loss=val_loss, clean_validation_accuracy=val_accuracy)
            if val_loss < best_loss - 0.0001:
                best_loss, best_epoch, best_state = val_loss, epoch+1, copy.deepcopy(model.state_dict())
        history.append(record)
        io.save_torch(progress, dict(signature=signature, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(), loader_rng=generator.get_state(),
                       history=history, best_loss=best_loss, best_epoch=best_epoch, best_state=best_state))
        io.write_csv(output / f"history/{stem}.csv", history)
        suffix = f" | own validation={record['clean_validation_accuracy']:.3f}" if validation is not None else ""
        print(f"CNN {stem} | {epoch+1:02d}/{epochs} | loss={loss_sum/seen:.4f} | assigned train={correct/seen:.3f}"
              f"{suffix} | {record['seconds']:.1f}s", flush=True)
    return model, history, best_epoch, best_loss


def select_cnn(output, config, data):
    path = output / "cnn_selection.json"
    if path.exists():
        return json.loads(path.read_text())
    print(f"CNN SELECTION: clean training only; {len(data['pilot_train'])} fit / {len(data['pilot_validation'])} validation; duplicate groups separated", flush=True)
    _, history, best_epoch, best_loss = run_cnn_epochs(output, config, data, data["pilot_train"], data["clean"],
                                                    config["max_epochs"], "selection_clean", data["pilot_validation"])
    if best_epoch < 1:
        raise ValueError("CNN did not select a finite validation checkpoint")
    selected = dict(selected_epochs=best_epoch, minimum_clean_validation_loss=best_loss,
                    clean_validation_accuracy_at_selected_epoch=history[best_epoch-1]["clean_validation_accuracy"],
                    selection_epochs_completed=len(history), maximum_epochs=config["max_epochs"],
                    selection_training_images=len(data["pilot_train"]), selection_validation_images=len(data["pilot_validation"]),
                    duplicate_group_crossings=0, public_samples_used=0,
                    final_protocol="initialize from scratch; refit all 2160 files for selected epochs at every noise level",
                    fixed_across_noise_levels=True)
    io.write_json(path, selected)
    print("CNN SELECTED " + json.dumps(selected), flush=True)
    return selected


def train_cnns(output, config, data, selected):
    for level in io.LEVELS:
        path = output / f"models/cnn_noise_{level}.pt"
        expected = evidence(output, config, data, level)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["evidence"] != expected or saved["epochs_completed"] != selected["selected_epochs"]:
                raise ValueError("Existing CNN has different training evidence")
            continue
        model, history, _, _ = run_cnn_epochs(output, config, data, np.arange(2160), data["targets"][level],
                                             selected["selected_epochs"], f"noise_{level}")
        if not all(r["training_files_seen"] == 2160 for r in history):
            raise ValueError("Final CNN must use all 2160 samples every epoch")
        io.save_torch(path, dict(state_dict=model.state_dict(), classes=data["classes"], architecture=CNN,
                                evidence=expected, epochs_completed=len(history)))
        io.write_json(output / f"models/cnn_noise_{level}_evidence.json", dict(**expected, architecture=CNN,
                      convolution_layers=sum(isinstance(m, nn.Conv2d) for m in model.modules()),
                      parameter_count=sum(p.numel() for p in model.parameters()), epochs_completed=len(history),
                      training_seconds=sum(r["seconds"] for r in history), pretrained=False))
        print(f"FINAL CNN {level}%: trained from scratch on all 2160 samples for {len(history)} epochs", flush=True)


def predict_cnn(model, images):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            batch = torch.from_numpy(images[start:start+128]).permute(0, 3, 1, 2).float().div(255)
            result.append(model(batch).argmax(1).numpy())
    return np.concatenate(result)


def training_results(output, config, data, features):
    """In-sample diagnostics only. Never load a public test input."""
    all_results = []
    for name, stem in (("BoVW + linear SVM", "bovw_linear_svm"), ("CNN", "cnn")):
        for level in io.LEVELS:
            if stem == "cnn":
                saved = torch.load(output / f"models/cnn_noise_{level}.pt", map_location="cpu", weights_only=True)
                model = NoiseCNN(len(data["classes"]))
                model.load_state_dict(saved["state_dict"])
                predicted = predict_cnn(model, data["images"])
            else:
                saved = io.joblib.load(output / f"models/bovw_linear_svm_noise_{level}.joblib")
                predicted = saved["classifier"].predict(features)
            records = [dict(sample_id=row["sample_id"], original_label=row["original_label"],
                            assigned_label=data["classes"][int(target)], predicted_label=data["classes"][int(p)],
                            correct_assigned=int(target == p), correct_original=int(original == p))
                       for row, target, original, p in zip(data["rows"], data["targets"][level], data["clean"], predicted)]
            io.write_csv(output / f"training_predictions/{stem}_noise_{level}.csv", records)
            matrices = {scope: confusion_matrix(targets, predicted, labels=np.arange(36))
                        for scope, targets in (("assigned", data["targets"][level]), ("original", data["clean"]))}
            io.save_npz(output / f"confusion_matrices/{stem}_noise_{level}.npz", classes=np.array(data["classes"]), **matrices)
            per_class = []
            for i, label in enumerate(data["classes"]):
                record = dict(sign=label)
                for scope, matrix in matrices.items():
                    support = int(matrix[i].sum())
                    record.update({f"{scope}_images": support, f"{scope}_correct": int(matrix[i, i]),
                                   f"{scope}_training_recall": float(matrix[i, i] / support) if support else ""})
                per_class.append(record)
            io.write_csv(output / f"per_class/{stem}_noise_{level}.csv", per_class)
            all_results.append(dict(model=name, noise_level=level, metric_scope="in_sample_training", training_images=2160,
                                    assigned_label_accuracy=float(accuracy_score(data["targets"][level], predicted)),
                                    original_label_accuracy=float(accuracy_score(data["clean"], predicted)),
                                    assigned_macro_f1=float(f1_score(data["targets"][level], predicted, average="macro")),
                                    original_macro_f1=float(f1_score(data["clean"], predicted, average="macro")),
                                    public_evaluated=False))
            print(f"TRAINING DIAGNOSTIC {name} {level}%: assigned={all_results[-1]['assigned_label_accuracy']:.3%}; original={all_results[-1]['original_label_accuracy']:.3%}", flush=True)
    io.write_csv(output / "training_results.csv", all_results)
    make_report(output, config, all_results, data)
    return all_results


def make_report(output, config, results, data):
    from matplotlib.backends.backend_pdf import PdfPages
    plt = io.plt
    directory = output / "plots"
    directory.mkdir(exist_ok=True)
    with PdfPages(output / "training_report.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, key, title in zip(axes, ("assigned_label_accuracy", "original_label_accuracy"),
                                  ("Agreement with training targets", "Agreement with original clean labels")):
            for offset, name, color in ((-0.18, "BoVW + linear SVM", "#3157b7"), (0.18, "CNN", "#14a085")):
                rows = [r for r in results if r["model"] == name]
                values = [100*r[key] for r in rows]
                bars = ax.bar(np.arange(3)+offset, values, width=0.36, color=color, label=name)
                ax.bar_label(bars, fmt="%.2f%%", padding=3)
            ax.set(xticks=np.arange(3), xticklabels=["0%", "10%", "20%"], ylim=(0, 110),
                   xlabel="Training label noise", ylabel="Training accuracy (%)", title=title)
            ax.legend(loc="lower left")
        fig.suptitle("BoVW + LINEAR SVM AND CNN | TRAINING RESULTS ONLY", fontsize=16, fontweight="bold")
        fig.text(0.5, 0.02, "2,160 training files per run; 60 source images per original sign. These are in-sample metrics. Public test set unused.", ha="center", fontsize=10)
        fig.tight_layout(rect=(0, 0.055, 1, 0.95))
        fig.savefig(directory / "training_accuracy.png", dpi=180)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        selection_history = io.read_csv(output / "history/selection_clean.csv")
        epochs = [int(r["epoch"]) for r in selection_history]
        axes[0].plot(epochs, [float(r["training_loss"]) for r in selection_history], label="Selection fit loss")
        axes[0].plot(epochs, [float(r["clean_validation_loss"]) for r in selection_history], label="Own grouped validation loss")
        selected = json.loads((output / "cnn_selection.json").read_text())
        axes[0].axvline(selected["selected_epochs"], color="gray", linestyle="--", label="Selected epoch")
        axes[0].set(title="CNN epoch selection within self-collected data", xlabel="Epoch", ylabel="Cross-entropy")
        axes[0].legend()
        for level in io.LEVELS:
            rows = io.read_csv(output / f"history/noise_{level}.csv")
            axes[1].plot([int(r["epoch"]) for r in rows], [float(r["training_loss"]) for r in rows], label=f"{level}% noise")
        axes[1].set(title="Final CNN fits: all 2,160 files each epoch", xlabel="Epoch", ylabel="Training cross-entropy")
        axes[1].legend()
        fig.suptitle("CNN LEARNING CURVES | PUBLIC DATA UNUSED", fontweight="bold")
        fig.tight_layout()
        fig.savefig(directory / "cnn_learning_curves.png", dpi=180)
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(15, 5))
        values, labels = [], []
        for stem, name in (("bovw_linear_svm", "BoVW + linear SVM"), ("cnn", "CNN")):
            for level in io.LEVELS:
                rows = io.read_csv(output / f"per_class/{stem}_noise_{level}.csv")
                values.append([100*float(r["original_training_recall"]) for r in rows])
                labels.append(f"{name}, {level}% noise")
        shown = ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
        ax.set(xticks=np.arange(36), xticklabels=data["classes"], yticks=np.arange(6), yticklabels=labels,
               xlabel="Original sign (60 training files per sign)", title="Per-sign training recall against original clean labels (%)")
        fig.colorbar(shown, ax=ax)
        fig.tight_layout()
        fig.savefig(directory / "per_sign_training_recall.png", dpi=180)
        pdf.savefig(fig)
        plt.close(fig)


def verify(output, config, data, features):
    saved_features = np.load(output / "cache/training_bovw.npz", allow_pickle=False)
    if not np.array_equal(features, saved_features["features"]):
        raise ValueError("Saved BoVW features changed")
    selected = json.loads((output / "bovw_selection.json").read_text())
    cnn_selected = json.loads((output / "cnn_selection.json").read_text())
    results = io.read_csv(output / "training_results.csv")
    checks = []
    for name, stem in (("BoVW + linear SVM", "bovw_linear_svm"), ("CNN", "cnn")):
        for level in io.LEVELS:
            if stem == "cnn":
                saved = torch.load(output / f"models/cnn_noise_{level}.pt", map_location="cpu", weights_only=True)
                model = NoiseCNN(36)
                model.load_state_dict(saved["state_dict"])
                predicted = predict_cnn(model, data["images"])
                history = io.read_csv(output / f"history/noise_{level}.csv")
                if len(history) != cnn_selected["selected_epochs"] or any(int(r["training_files_seen"]) != 2160 for r in history):
                    raise ValueError("CNN history omitted training files or epochs")
            else:
                saved = io.joblib.load(output / f"models/{stem}_noise_{level}.joblib")
                if not isinstance(saved["classifier"], LinearSVC) or saved["classifier"].n_features_in_ != selected["words"]*2:
                    raise ValueError("Requested BoVW + linear SVM architecture not saved")
                rebuilt = fit_linear_svm(features, data["targets"][level], selected["C"], config["seed"])
                if not np.allclose(rebuilt.coef_, saved["classifier"].coef_, atol=1e-8, rtol=1e-8):
                    raise ValueError("Reproduced full-data linear SVM fit differs")
                if not np.allclose(rebuilt.intercept_, saved["classifier"].intercept_, atol=1e-8, rtol=1e-8):
                    raise ValueError("Reproduced linear SVM intercept differs")
                predicted = saved["classifier"].predict(features)
            if saved["evidence"] != evidence(output, config, data, level):
                raise ValueError("Saved model training evidence differs")
            predictions = io.read_csv(output / f"training_predictions/{stem}_noise_{level}.csv")
            if len(predictions) != 2160 or [r["sample_id"] for r in predictions] != data["ids"]:
                raise ValueError("Training predictions have different sample identities")
            recorded = np.array([data["classes"].index(r["predicted_label"]) for r in predictions])
            if not np.array_equal(recorded, predicted):
                raise ValueError("Saved model predictions do not reproduce CSV")
            result = next(r for r in results if r["model"] == name and int(r["noise_level"]) == level)
            with np.load(output / f"confusion_matrices/{stem}_noise_{level}.npz", allow_pickle=False) as matrices:
                for scope, targets in (("assigned", data["targets"][level]), ("original", data["clean"])):
                    measured = float(accuracy_score(targets, predicted))
                    if abs(measured - float(result[f"{scope}_label_accuracy"])) > 1e-12:
                        raise ValueError("Training accuracy does not reproduce")
                    if not np.array_equal(matrices[scope], confusion_matrix(targets, predicted, labels=np.arange(36))):
                        raise ValueError("Training confusion matrix does not reproduce")
            checks.append(dict(model=name, noise_level=level, training_files=2160, saved_predictions_reproduced=True,
                               assigned_and_original_metrics_recomputed=True, training_evidence_verified=True))
    sources = json.loads((output / "source_hashes.json").read_text())
    for path, expected in sources.items():
        if io.sha256(ROOT / path) != expected:
            raise ValueError(f"Source changed during training: {path}")
    audit = json.loads((output / "bovw_cv_audit.json").read_text())
    if any(r["duplicate_group_crossings"] or r["public_samples_used"] for r in audit):
        raise ValueError("Invalid model-selection split")
    report = dict(status="passed", training_files_per_model=2160, original_images_per_sign=60,
                  noise_changed_labels=[0, 216, 432], final_models=6,
                  metric_scope="in-sample training; not generalization accuracy",
                  public_training=False, public_testing=False, original_sources_unchanged=True,
                  checks=checks)
    io.write_json(output / "verification.json", report)
    print("VERIFIED: all six saved models, full-data training targets, reproduced training predictions, and unchanged sources; public set unused", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=("prepare", "train", "verify"), default="train")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()) or output == (ROOT / "results").resolve():
        parser.error("Use a separate run folder under results")
    if args.max_epochs < 1 or args.threads < 1:
        parser.error("Epoch and thread counts must be positive")
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.use_deterministic_algorithms(True)
    source_names = ("src/train_label_noise_models.py", "src/label_noise_baselines.py",
                    "src/feature_image_experiment.py", "src/feature_image_inputs.py", "src/prepare_public_test_sample.py")
    config = dict(seed=42, max_epochs=args.max_epochs, threads=args.threads, cnn=CNN, bovw=BOVW,
                  surf=SURF_OPTIONS, surf_provider="mahotas 1.4.19", training_images_per_noise=2160,
                  noise_levels=[0, 10, 20], public_training=False, public_testing=False,
                  inputs="Label_Noise_Experiments feature PNGs; red=SURF heatmap, green=skeleton",
                  source_code_sha256={name: io.sha256(ROOT / name) for name in source_names},
                  input_manifests_sha256={str(level): io.sha256(ROOT / f"results/feature_input_run/manifests/train_noise_{level}.csv") for level in io.LEVELS})
    path = output / "experiment_config.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text()) != config:
            parser.error("Resume requires identical source, inputs and settings")
    else:
        io.write_json(path, config)
        for relative in source_names:
            with io.atomic_stream(output / "source_code" / relative) as stream:
                stream.write((ROOT / relative).read_bytes())
    io.write_json(output / "run_status.json", dict(status="running", phase=args.phase, public_testing=False))
    with threadpool_limits(limits=args.threads):
        data = prepare_training(output, config)
        if args.phase == "prepare":
            io.write_json(output / "run_status.json", dict(status="prepared", public_testing=False))
            return
        if args.phase == "train":
            svm_selected = select_bovw(output, config, data)
            features = train_svms(output, config, data, svm_selected)
            cnn_selected = select_cnn(output, config, data)
            train_cnns(output, config, data, cnn_selected)
            training_results(output, config, data, features)
        else:
            vocabulary = io.joblib.load(output / "models/bovw_vocabulary.joblib")
            features = encode_bovw(data["pairs"], vocabulary)
        verify(output, config, data, features)
    io.write_json(output / "run_status.json", dict(status="complete", final_models=6,
                  training_images_each=2160, public_training=False, public_testing=False,
                  report="training_report.pdf", verification="passed"))


if __name__ == "__main__":
    main()
