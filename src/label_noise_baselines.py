"""All-self-data ISL baselines, grouped CV, and one frozen public-only test sample.

Run: python -B -u -m src.label_noise_baselines --resume
Original photographs and label CSVs are read-only. All artifacts go under results/.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import csv
import hashlib
from importlib import metadata
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "results/cache/matplotlib"))
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
LEVELS = (0, 10, 20)
PREPROCESSING = "original-photo-exif-rgb-cv2-gray-inter-area-64-v1"
HOG_SETTINGS = dict(window=[64, 64], block=[16, 16], stride=[8, 8], cell=[8, 8], bins=9)
GRID = {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": ["scale", 0.0001, 0.001]}
CNN_SETTINGS = dict(channels=[16, 32, 64], head_units=128, dropout=0.35, learning_rate=0.001,
                    weight_decay=0.0001, batch_size=64, rotation_degrees=8.0, translation_fraction=0.04)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    if isinstance(value, np.ndarray):
        return hashlib.sha256(str((value.shape, str(value.dtype))).encode() + value.tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def replace(temporary, final):
    for attempt in range(7):
        try:
            temporary.replace(final)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.1 * 2 ** attempt)


@contextmanager
def atomic_stream(path, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    kwargs = {} if "b" in mode else dict(encoding="utf-8", newline="")
    with temporary.open(mode, **kwargs) as stream:
        yield stream
    replace(temporary, path)


def write_json(path, value):
    with atomic_stream(path, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with atomic_stream(path, "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_npz(path, **arrays):
    with atomic_stream(path) as stream:
        np.savez_compressed(stream, **arrays)


def save_torch(path, value):
    with atomic_stream(path) as stream:
        torch.save(value, stream)


def save_joblib(path, value):
    with atomic_stream(path) as stream:
        joblib.dump(value, stream, compress=3)


def group_rows(rows, key="raw_gray64_sha256"):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    for group, members in groups.items():
        if not group or len({r["original_label"] for r in members}) != 1:
            raise ValueError("Duplicate group has missing identity or conflicting clean labels")
    return dict(groups)


def select_exact_groups(groups, candidates, train_count, former_test_count):
    """Subset-sum in two dimensions: include WHOLE groups, never individual copies."""
    target = (train_count, former_test_count)
    parents = {(0, 0): None}
    if target == (0, 0):
        return []
    for key in candidates:
        members = groups[key]
        first = sum(r["existing_split"] == "train" for r in members)
        second = len(members) - first
        for x, y in list(parents):
            nxt = (x + first, y + second)
            if nxt[0] <= target[0] and nxt[1] <= target[1] and nxt not in parents:
                parents[nxt] = ((x, y), key)
        if target in parents:
            selected = []
            cursor = target
            while cursor != (0, 0):
                cursor, key = parents[cursor]
                selected.append(key)
            return selected
    raise ValueError(f"Cannot achieve exact noise counts {target} without splitting duplicate groups")


def make_noise(rows, classes, seed):
    groups = group_rows(rows)
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    old_count = sum(r["existing_split"] == "train" for r in rows)
    selected = set()
    previous_old = previous_new = 0
    assignments = {}
    wrong_rng = random.Random(seed + 1)
    wrong = {key: wrong_rng.choice([c for c in classes if c != groups[key][0]["original_label"]]) for key in sorted(groups)}
    for level in LEVELS:
        target_total = round(len(rows) * level / 100)
        target_old = round(old_count * level / 100)
        target_new = target_total - target_old
        additions = select_exact_groups(groups, [key for key in ordered if key not in selected],
                                        target_old - previous_old, target_new - previous_new)
        selected.update(additions)
        assignments[level] = {r["sample_id"]: wrong[key] if key in selected else r["original_label"]
                              for key, members in groups.items() for r in members}
        assert sum(assignments[level][r["sample_id"]] != r["original_label"] for r in rows) == target_total
        previous_old, previous_new = target_old, target_new
    return assignments


def build_folds(y, groups, seed, n_splits=5):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    seen = np.zeros(len(y), dtype=int)
    for training, held_out in folds:
        if set(groups[training]) & set(groups[held_out]):
            raise ValueError("Duplicate group crosses a CV fold")
        if set(y[training]) != set(y) or set(y[held_out]) != set(y):
            raise ValueError("A CV partition omits a clean class")
        seen[held_out] += 1
    if not np.all(seen == 1):
        raise ValueError("Every training file must occur in exactly one CV held-out fold")
    return folds


def sample_public(inventory, classes, count, seed):
    by_class = defaultdict(list)
    for row in inventory:
        if not row["error"] and row["class"] in classes:
            by_class[row["class"]].append(row)
    shared = sorted(by_class)
    rng = np.random.default_rng(seed)
    base, extra = divmod(count, len(shared))
    larger = set(rng.permutation(shared)[:extra])
    selected = []
    for label in shared:
        candidates = sorted(by_class[label], key=lambda r: r["path"])
        take = base + (label in larger)
        if take > len(candidates):
            raise ValueError("Insufficient public images for the stratified sample")
        indices = rng.choice(len(candidates), size=take, replace=False)
        for index in indices:
            row = candidates[index]
            selected.append(dict(image_path=row["path"], original_label=label, class_index=classes.index(label),
                                 file_sha256=row["file_sha256"], gray64_sha256=row["gray64_sha256"]))
    selected.sort(key=lambda r: (r["original_label"], r["image_path"]))
    if len(selected) != count or len({r["image_path"] for r in selected}) != count:
        raise ValueError("Public sample size/identities are invalid")
    return selected


def checked_input(relative_path, allowed_folder):
    path = (ROOT / relative_path).resolve()
    if not path.is_relative_to((ROOT / allowed_folder).resolve()) or not path.is_file():
        raise ValueError(f"Invalid input path: {relative_path}")
    return path


def decode_photo(row):
    path = checked_input(row["image_path"], row["allowed_folder"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Image changed since inspection: {path}")
    with Image.open(BytesIO(payload)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
    if hashlib.sha256(gray.tobytes()).hexdigest() != row["gray64_sha256"]:
        raise ValueError(f"Preprocessing differs from inspected image: {path}")
    stat = path.stat()
    state = dict(image_path=row["image_path"], file_sha256=row["file_sha256"], file_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return gray, state


def input_cache(output, name, rows):
    signature = digest(dict(preprocessing=PREPROCESSING, rows=rows))
    path = output / "cache" / f"{name}.npz"
    metadata_path = output / "cache" / f"{name}.json"
    if path.is_file() and metadata_path.is_file():
        info = json.loads(metadata_path.read_text())
        if info["signature"] != signature:
            raise ValueError(f"Cached input configuration changed: {name}")
        for state in info["source_states"]:
            source = ROOT / state["image_path"]
            stat = source.stat()
            if stat.st_size != state["file_bytes"] or stat.st_mtime_ns != state["mtime_ns"]:
                if sha256(source) != state["file_sha256"]:
                    raise ValueError(f"Cached source image changed: {source}")
        with np.load(path, allow_pickle=False) as archive:
            images = archive["images"]
        if digest(images) != info["array_sha256"]:
            raise ValueError("Corrupt image cache")
        print(f"CACHE {name}: {len(images):,} images", flush=True)
        return images, info["array_sha256"]
    print(f"PREPROCESS {name}: {len(rows):,} original photographs", flush=True)
    images, states = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (image, state) in enumerate(pool.map(decode_photo, rows), 1):
            images.append(image)
            states.append(state)
            if index % 500 == 0:
                print(f"  {name}: {index:,}/{len(rows):,}", flush=True)
    images = np.stack(images)
    array_hash = digest(images)
    save_npz(path, images=images)
    write_json(metadata_path, dict(signature=signature, array_sha256=array_hash, source_states=states))
    return images, array_hash


def make_hog():
    return cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def hog_cache(output, name, images, input_hash):
    path = output / "cache" / f"{name}_hog.npz"
    signature = digest(dict(input_hash=input_hash, settings=HOG_SETTINGS))
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            if archive["signature"].item() != signature:
                raise ValueError("HOG cache signature changed")
            return archive["features"]
    hog = make_hog()
    features = np.stack([hog.compute(image).ravel() for image in images]).astype(np.float32)
    save_npz(path, features=features, signature=np.array(signature))
    return features


def prepare(output, config):
    inspection = output / "inspection"
    # Inspection lives at results/inspection even when a fresh output directory is used.
    if not inspection.is_dir():
        inspection = ROOT / "results" / "inspection"
    audit = json.loads((inspection / "dataset_audit.json").read_text())
    for path, expected in audit["source_metadata_sha256"].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Dataset metadata changed since inspection: {path}")
    rows = sorted(read_csv(inspection / "source_catalog.csv"), key=lambda r: r["sample_id"])
    inventory = read_csv(inspection / "public_image_inventory.csv")
    classes = sorted({r["original_label"] for r in rows})
    if len(rows) != 2160 or len(classes) != 36 or len({r["sample_id"] for r in rows}) != 2160:
        raise ValueError("Expected the inspected 2,160-sample, 36-class self-collected catalog")
    if {r["raw_file_sha256"] for r in rows} & {r["file_sha256"] for r in inventory}:
        raise ValueError("A training original exactly matches the public dataset")
    source_rows = [dict(image_path=r["raw_path"], file_sha256=r["raw_file_sha256"],
                        gray64_sha256=r["raw_gray64_sha256"], allowed_folder="data") for r in rows]
    images, input_hash = input_cache(output, "self", source_rows)
    groups = np.array([hashlib.sha256(image.tobytes()).hexdigest() for image in images])
    if len(set(groups)) != 1309 or any(group != row["raw_gray64_sha256"] for group, row in zip(groups, rows)):
        raise ValueError("Unexpected original-image duplicate groups")
    y_clean = np.array([classes.index(r["original_label"]) for r in rows], dtype=np.int64)
    assignments = make_noise(rows, classes, config["seed"])
    targets = {level: np.array([classes.index(assignments[level][r["sample_id"]]) for r in rows], dtype=np.int64) for level in LEVELS}
    folds = build_folds(y_clean, groups, config["seed"])
    fold_id = np.empty(len(rows), dtype=int)
    fold_audit = []
    for fold, (training, held_out) in enumerate(folds):
        fold_id[held_out] = fold
        fold_audit.append(dict(fold=fold, training_files=len(training), cv_held_out_files=len(held_out),
                               training_groups=len(set(groups[training])), cv_held_out_groups=len(set(groups[held_out])),
                               group_crossings=len(set(groups[training]) & set(groups[held_out]))))
    write_csv(output / "manifests" / "cv_folds.csv", [dict(sample_id=r["sample_id"], group_sha256=group,
              original_label=r["original_label"], cv_held_out_fold=int(fold)) for r, group, fold in zip(rows, groups, fold_id)])
    write_json(output / "cv_fold_audit.json", fold_audit)
    noise_summary = []
    for level in LEVELS:
        records = []
        for row, group, assigned in zip(rows, groups, targets[level]):
            previous = row[f"existing_assigned_label_{level}"]
            label = classes[int(assigned)]
            records.append(dict(sample_id=row["sample_id"], image_path=row["raw_path"], signer=row["signer"],
                                group_sha256=group, original_label=row["original_label"], assigned_label=label,
                                is_noisy=label != row["original_label"], former_split=row["existing_split"],
                                previous_assigned_label=previous, previous_assignment_changed=bool(previous and previous != label)))
        manifest = output / "manifests" / f"train_noise_{level}.csv"
        write_csv(manifest, records)
        changed = targets[level] != y_clean
        old_mask = np.array([r["existing_split"] == "train" for r in rows])
        noise_summary.append(dict(noise_level=level, training_files=len(rows), unique_images=len(set(groups)),
                                  changed_labels=int(changed.sum()), actual_noise_fraction=float(changed.mean()),
                                  actual_noise_percent=100 * float(changed.mean()),
                                  changed_former_1512=int(changed[old_mask].sum()), changed_other_648=int(changed[~old_mask].sum()),
                                  changed_groups=len(set(groups[changed])),
                                  provided_assignments_replaced=sum(r["previous_assignment_changed"] for r in records),
                                  manifest_sha256=sha256(manifest), targets_sha256=digest(targets[level])))
    write_csv(output / "noise_summary.csv", noise_summary)
    save_npz(output / "manifests" / "targets.npz", original=y_clean, groups=groups,
             sample_ids=np.array([r["sample_id"] for r in rows]), **{f"noise_{k}": v for k, v in targets.items()})
    public_rows = sample_public(inventory, classes, config["public_sample_size"], config["seed"])
    public_path = output / "manifests" / "public_test_files.csv"
    if public_path.exists():
        previous = read_csv(public_path)
        if [r["image_path"] for r in previous] != [r["image_path"] for r in public_rows]:
            raise ValueError("The frozen public file list changed")
    write_csv(public_path, public_rows)
    sample_counts = Counter(r["original_label"] for r in public_rows)
    write_csv(output / "class_mapping.csv", [dict(class_index=i, class_name=label, self_training_files=int((y_clean == i).sum()),
              public_sample_files=sample_counts[label], public_supported=label in sample_counts) for i, label in enumerate(classes)])
    shared_indices = [classes.index(label) for label in sorted(sample_counts)]
    write_json(output / "preparation.json", dict(training_files=len(rows), unique_training_images=len(set(groups)),
               classes=classes, shared_classes=[classes[i] for i in shared_indices], input_array_sha256=input_hash,
               public_manifest_sha256=sha256(public_path), public_test_files=len(public_rows),
               noise_summary=noise_summary, original_source_catalog_sha256=sha256(inspection / "source_catalog.csv"),
               source_metadata_sha256=audit["source_metadata_sha256"], input_representation=PREPROCESSING,
               excluded_public_copies="data/1 (355 files); only the mapped 2,160 originals are used",
               label_policy="Regenerated group-consistent nested noise; former subset corruption COUNTS retained, individual old noisy assignments replaced as needed"))
    print("PREPARED " + json.dumps(noise_summary), flush=True)
    return dict(rows=rows, classes=classes, images=images, input_hash=input_hash, groups=groups, y_clean=y_clean,
                targets=targets, folds=folds, public_rows=public_rows, shared_indices=shared_indices)


def svm_pipeline(C, gamma, seed):
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", SVC(kernel="rbf", C=C, gamma=gamma, cache_size=256,
                                  probability=False, random_state=seed))])


def common_evidence(output, config, data, level):
    return dict(config_sha256=digest(config), training_images=len(data["rows"]), unique_training_images=len(set(data["groups"])),
                training_input_sha256=data["input_hash"], training_targets_sha256=digest(data["targets"][level]),
                training_manifest_sha256=sha256(output / "manifests" / f"train_noise_{level}.csv"),
                noise_level=level, seed=config["seed"], pretrained=False,
                target_source="results manifest assigned_label; all 2,160 files; no own held-out set")


def train_svms(output, config, data, features):
    selection_path = output / "svm_selection.json"
    best_clean = None
    if selection_path.exists():
        selected = json.loads(selection_path.read_text())
        if selected["config_sha256"] != digest(config):
            raise ValueError("SVM selection configuration changed")
    else:
        print("SVM CV: 9 candidates x 5 grouped folds, clean training data only", flush=True)
        search = GridSearchCV(svm_pipeline(1.0, "scale", config["seed"]), GRID, cv=data["folds"],
                              scoring="accuracy", n_jobs=1, refit=True, return_train_score=False, verbose=1,
                              error_score="raise")
        started = time.perf_counter()
        search.fit(features, data["y_clean"])
        selected = dict(C=search.best_params_["svc__C"], gamma=search.best_params_["svc__gamma"],
                        clean_grouped_cv_accuracy=float(search.best_score_), selected_on_noise_level=0,
                        fixed_across_noise_levels=True, folds=5, config_sha256=digest(config),
                        clean_full_data_refit_seconds=float(search.refit_time_),
                        selection_seconds=time.perf_counter() - started)
        trials = [dict(C=p["svc__C"], gamma=p["svc__gamma"], mean_cv_accuracy=float(search.cv_results_["mean_test_score"][i]),
                       std_cv_accuracy=float(search.cv_results_["std_test_score"][i]),
                       **{f"fold_{k}_accuracy": float(search.cv_results_[f"split{k}_test_score"][i]) for k in range(5)})
                  for i, p in enumerate(search.cv_results_["params"])]
        write_csv(output / "svm_cv_results.csv", trials)
        best_clean = search.best_estimator_
        # Persist the selected full-clean fit before publishing completed selection metadata.
        save_joblib(output / "models" / "selected_clean_svm.joblib", best_clean)
        write_json(selection_path, selected)
    if best_clean is None:
        best_clean = joblib.load(output / "models" / "selected_clean_svm.joblib")
    print("SVM SELECTED " + json.dumps(selected), flush=True)
    for level in LEVELS:
        path = output / "models" / f"svm_noise_{level}.joblib"
        evidence = common_evidence(output, config, data, level)
        if path.exists():
            saved = joblib.load(path)
            if saved["evidence"] != {**evidence, **saved["fit"]}:
                raise ValueError("SVM artifact does not match the current training manifest")
            print(f"SVM noise {level}: saved fit reused", flush=True)
            continue
        started = time.perf_counter()
        classifier = best_clean if level == 0 else svm_pipeline(selected["C"], selected["gamma"], config["seed"])
        if level:
            classifier.fit(features, data["targets"][level])
        if classifier["svc"].fit_status_ != 0:
            raise ValueError("SVM did not converge")
        fit = dict(C=selected["C"], gamma=selected["gamma"], effective_gamma=float(classifier["svc"]._gamma),
                   feature_dimensions=features.shape[1], training_seconds=(selected["clean_full_data_refit_seconds"] if level == 0 else time.perf_counter() - started),
                   fit_completed=True, scaler_samples_seen=int(classifier["scaler"].n_samples_seen_))
        save_joblib(path, dict(pipeline=classifier, fit=fit, evidence={**evidence, **fit}))
        write_json(output / "models" / f"svm_noise_{level}_evidence.json", {**evidence, **fit})
        print(f"SVM noise {level}: trained on all {len(features):,} files", flush=True)


class SmallCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        previous = 1
        for channels in CNN_SETTINGS["channels"]:
            layers.extend([nn.Conv2d(previous, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
                           nn.ReLU(inplace=True), nn.MaxPool2d(2)])
            previous = channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, CNN_SETTINGS["head_units"]),
                                  nn.ReLU(inplace=True), nn.Dropout(CNN_SETTINGS["dropout"]),
                                  nn.Linear(CNN_SETTINGS["head_units"], classes))

    def forward(self, images):
        return self.head(self.features(images))


class TrainingImages(Dataset):
    def __init__(self, images, targets):
        self.images = torch.from_numpy(images).unsqueeze(1)
        self.targets = torch.from_numpy(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index].float().div(255), self.targets[index]


def augment(images):
    count = len(images)
    angle = (torch.rand(count) * 2 - 1) * CNN_SETTINGS["rotation_degrees"] * np.pi / 180
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle)
    theta[:, 0, 1] = -torch.sin(angle)
    theta[:, 1, 0] = torch.sin(angle)
    theta[:, :, 2] = (torch.rand(count, 2) * 2 - 1) * CNN_SETTINGS["translation_fraction"] * 2
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)


def train_cnns(output, config, data):
    for level in LEVELS:
        evidence = common_evidence(output, config, data, level)
        final_path = output / "models" / f"cnn_noise_{level}.pt"
        if final_path.exists():
            saved = torch.load(final_path, map_location="cpu", weights_only=False)
            if saved["evidence"] != evidence or saved["epochs_completed"] != config["epochs"]:
                raise ValueError("CNN artifact does not match this configuration")
            print(f"CNN noise {level}: saved fit reused", flush=True)
            continue
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        generator = torch.Generator().manual_seed(config["seed"])
        model = SmallCNN(len(data["classes"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=CNN_SETTINGS["learning_rate"], weight_decay=CNN_SETTINGS["weight_decay"])
        loader = DataLoader(TrainingImages(data["images"], data["targets"][level]), batch_size=CNN_SETTINGS["batch_size"],
                            shuffle=True, generator=generator, num_workers=0, drop_last=False)
        checkpoint_path = output / "models" / f"cnn_noise_{level}_progress.pt"
        history = []
        training_seconds = 0.0
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if saved["evidence"] != evidence:
                raise ValueError("CNN progress has different training labels/settings")
            model.load_state_dict(saved["state_dict"])
            optimizer.load_state_dict(saved["optimizer"])
            history = saved["history"]
            training_seconds = saved["training_seconds"]
            torch.set_rng_state(saved["torch_rng"])
            generator.set_state(saved["loader_rng"])
            print(f"CNN noise {level}: resuming after epoch {len(history)}", flush=True)
        for epoch in range(len(history), config["epochs"]):
            started = time.perf_counter()
            model.train()
            summed_loss = correct = seen = 0
            for images, targets in loader:
                images = augment(images)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                seen += len(targets)
                summed_loss += float(loss.detach()) * len(targets)
                correct += int((logits.detach().argmax(1) == targets).sum())
            if seen != 2160:
                raise ValueError("CNN epoch did not use every training file")
            elapsed = time.perf_counter() - started
            training_seconds += elapsed
            history.append(dict(epoch=epoch + 1, training_loss=summed_loss / seen,
                                assigned_training_accuracy=correct / seen, training_files_seen=seen, seconds=elapsed))
            save_torch(checkpoint_path, dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                       training_seconds=training_seconds, evidence=evidence, torch_rng=torch.get_rng_state(), loader_rng=generator.get_state()))
            write_csv(output / "history" / f"cnn_noise_{level}.csv", history)
            print(f"CNN noise {level} | epoch {epoch+1:02d}/{config['epochs']} | loss={summed_loss/seen:.4f} | assigned-train={correct/seen:.3f} | {elapsed:.1f}s", flush=True)
        save_torch(final_path, dict(state_dict=model.state_dict(), evidence=evidence, classes=data["classes"],
                   cnn_settings=CNN_SETTINGS, epochs_completed=len(history), training_seconds=training_seconds,
                   parameter_count=sum(p.numel() for p in model.parameters())))
        write_json(output / "models" / f"cnn_noise_{level}_evidence.json", dict(**evidence, epochs_completed=len(history),
                   training_seconds=training_seconds, cnn_settings=CNN_SETTINGS))


def predict_svm(classifier, features):
    chunks = []
    for start in range(0, len(features), 500):
        chunks.append(classifier.predict(features[start:start + 500]))
    return np.concatenate(chunks)


def predict_cnn(model, images):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            batch = torch.from_numpy(images[start:start + 128]).unsqueeze(1).float().div(255)
            chunks.append(model(batch).argmax(1).numpy())
    return np.concatenate(chunks)


def test_metrics(y, predicted, shared_indices, classes):
    matrix = confusion_matrix(y, predicted, labels=np.arange(len(classes)))
    accuracy = float(accuracy_score(y, predicted))
    macro_f1 = float(f1_score(y, predicted, labels=shared_indices, average="macro", zero_division=0))
    per_class = []
    for i, label in enumerate(classes):
        support = int(matrix[i].sum())
        correct = int(matrix[i, i])
        per_class.append(dict(class_index=i, class_name=label, public_test_images=support, correct=correct,
                              per_class_accuracy=correct / support if support else "", public_supported=support > 0))
    return accuracy, macro_f1, matrix, per_class


def plot_matrix(matrix, classes, path, title):
    fig, ax = plt.subplots(figsize=(13, 11))
    shown = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    fig.colorbar(shown, ax=ax, fraction=0.04, pad=0.02)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)), xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="True class", title=title)
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=5,
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_results(output, results):
    for selected in (None, "SVM", "CNN"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in ("SVM", "CNN"):
            if selected and selected != model:
                continue
            rows = sorted([r for r in results if r["model"] == model], key=lambda r: r["noise_level"])
            xs, ys = [r["noise_level"] for r in rows], [100 * r["accuracy"] for r in rows]
            ax.plot(xs, ys, marker="o", label=model)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, 7), textcoords="offset points", ha="center")
        ax.set(xlabel="Training label noise (%)", ylabel="Public test accuracy (%)", xticks=list(LEVELS),
               ylim=(0, 100), title="Fixed 10,000-image public test sample")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        directory = output / "plots"
        directory.mkdir(exist_ok=True)
        fig.savefig(directory / f"accuracy_vs_noise_{selected.lower() if selected else 'combined'}.png", dpi=220)
        plt.close(fig)


def evaluate(output, config, data):
    # This phase runs only after ALL six model fits have completed.
    if not all((output / "models" / f"{model}_noise_{level}.{suffix}").exists()
               for level in LEVELS for model, suffix in (("svm", "joblib"), ("cnn", "pt"))):
        raise ValueError("Complete all six training runs before public evaluation")
    public_manifest_hash = sha256(output / "manifests" / "public_test_files.csv")
    public_input_rows = [{**r, "allowed_folder": "Download data"} for r in data["public_rows"]]
    images, image_hash = input_cache(output, "public_10000", public_input_rows)
    features = hog_cache(output, "public_10000", images, image_hash)
    y = np.array([r["class_index"] for r in data["public_rows"]], dtype=np.int64)
    results = []
    for model_name in ("SVM", "CNN"):
        for level in LEVELS:
            stem = f"{model_name.lower()}_noise_{level}"
            started = time.perf_counter()
            if model_name == "SVM":
                saved = joblib.load(output / "models" / f"{stem}.joblib")
                predicted = predict_svm(saved["pipeline"], features)
            else:
                saved = torch.load(output / "models" / f"{stem}.pt", map_location="cpu", weights_only=False)
                model = SmallCNN(len(data["classes"]))
                model.load_state_dict(saved["state_dict"])
                predicted = predict_cnn(model, images)
            accuracy, macro_f1, matrix, per_class = test_metrics(y, predicted, data["shared_indices"], data["classes"])
            prediction_rows = [dict(image_path=row["image_path"], original_label=row["original_label"],
                                    predicted_label=data["classes"][int(p)], correct=int(t == p))
                               for row, t, p in zip(data["public_rows"], y, predicted)]
            write_csv(output / "predictions" / f"{stem}.csv", prediction_rows)
            write_csv(output / "per_class" / f"{stem}.csv", per_class)
            save_npz(output / "confusion_matrices" / f"{stem}.npz", counts=matrix, classes=np.array(data["classes"]))
            plot_matrix(matrix, data["classes"], output / "confusion_matrices" / f"{stem}.png",
                        f"{model_name}, {level}% training-label noise; public sample n=10,000")
            write_json(output / "predictions" / f"{stem}_evidence.json", dict(model=model_name, noise_level=level,
                       public_manifest_sha256=public_manifest_hash, public_input_sha256=image_hash,
                       predictions_sha256=digest(predicted), test_images=len(y),
                       model_sha256=sha256(output / "models" / f"{stem}.{'joblib' if model_name == 'SVM' else 'pt'}"),
                       accuracy=accuracy, macro_f1=macro_f1, evaluation_seconds=time.perf_counter() - started))
            results.append(dict(model=model_name, noise_level=level, test_set="public_10000", accuracy=accuracy, macro_f1=macro_f1))
            write_csv(output / "results.csv", results, ["model", "noise_level", "test_set", "accuracy", "macro_f1"])
            print(f"PUBLIC {model_name} noise {level}: accuracy={100*accuracy:.2f}% macro-F1={macro_f1:.4f}", flush=True)
    plot_results(output, results)
    write_readme(output, config, data, results)
    return results


def write_readme(output, config, data, results=None):
    noise = read_csv(output / "noise_summary.csv")
    lines = ["# ISL label-noise baselines: all self-collected files, public test only", "",
             "This is the revised experiment. It supersedes the preliminary split proposal in inspection/README.md.", "",
             "Train all 2,160 mapped original photographs (1,309 unique image contents), separately at 0%, 10%, and 20% label noise. "
             "There is no own validation/test split or own-test accuracy. Public data never trains a model or fits preprocessing. "
             "The 355 public copies under data/1 are excluded. Original images, feature images, and label CSVs are unchanged.", "",
             "## Rerun", "", "From the repository root, using the installed Python environment:", "",
             "```powershell", "python -B -m unittest tests.test_label_noise_baselines -v",
             "python -B -u -m src.label_noise_baselines --resume",
             "python -B -u -m src.label_noise_baselines --phase verify --resume", "```", "",
             "Default outputs are ./results. Use --output results_new for another experiment. "
             "--phase prepare writes manifests/caches only; --phase train fits all models; --phase evaluate evaluates saved models. "
             "Resume requires matching configuration, code checksum, and inspection metadata. CNN progress resumes at an epoch boundary. "
             "Dataset source checksums are verified when caches are created; subsequent cache reuse checks source paths/sizes/timestamps, "
             "rehashing sources if metadata changes. Input arrays have independent checksums.", "",
             "Dependencies: NumPy, Pillow, OpenCV, scikit-learn, torch (PyTorch), Matplotlib, joblib, threadpoolctl. "
             "Exact installed versions are in environment.json. No pretrained classifier or public-training experiment is included.", "",
             "## Noise labels and reproducibility", "",
             f"Seed {config['seed']} controls group selection, folds, public sampling, initialization, and minibatch ordering. "
             f"Seed {config['seed']+1} chooses wrong labels uniformly from the other 35 classes. "
             "Exact subset-sum selection changes whole duplicate groups; the 10% group/label assignments are nested in 20%. "
             "Counts within the former 1,512/648 subsets are retained at 151/65 (10%) and 302/130 (20%). "
             "Individual existing noisy labels are regenerated: the supplied 10%/20% versions had 72/133 groups with conflicting "
             "assigned labels among identical images. The new manifests retain both previous labels and replacement flags for audit. "
             "No source CSV is modified.", "",
             "| Noise | Training files | Changed labels | Actual fraction | Changed former 1,512 | Changed other 648 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in noise:
        lines.append(f"| {row['noise_level']}% | {row['training_files']} | {row['changed_labels']} | {float(row['actual_noise_fraction']):.6f} | {row['changed_former_1512']} | {row['changed_other_648']} |")
    lines += ["", "## Inputs and models", "",
              "Both datasets start from photographs and use the SAME fixed EXIF orientation, RGB-to-grayscale conversion, "
              "and OpenCV INTER_AREA resize to 64x64. Existing SURF/skeleton composites and preprocessed landmark overlays are not used. "
              "SVM uses OpenCV HOG (16x16 blocks, 8x8 stride/cells, 9 bins; 1,764 features), StandardScaler and RBF SVC. "
              "C={0.1,1,10}, gamma={scale,0.0001,0.001} are compared by five-fold StratifiedGroupKFold on CLEAN training labels only. "
              "Every scaler is inside the CV pipeline and fits only that fold's training files. "
              "Selected C/gamma stay fixed across noise levels; final scalers fit all 2,160 training files. "
              "The clean GridSearchCV full-data refit is reused as the final 0% SVM. CV scores are model-selection scores, not own-test accuracy.", "",
              f"CNN: three Conv/BatchNorm/ReLU/MaxPool blocks (16/32/64 channels), adaptive 4x4 pooling, a 128-unit dense head, "
              f"dropout 0.35 and 36 logits. Adam lr=0.001, weight decay=0.0001, batch size=64; exactly {config['epochs']} epochs. "
              "Light training-only augmentation uses rotations within 8 degrees and translations within 4%; no flips. "
              "Inputs divide by 255; no learned normalization uses public data. Settings and initial/minibatch RNG seeds are paired across noise levels. "
              "There is no validation-based checkpoint choice or public-set early stopping. All six fits finish before public evaluation.", "",
              "## Public test and class mapping", "",
              "manifests/public_test_files.csv freezes the exact 10,000 test paths and image checksums for all six runs. "
              "The fixed class-stratified sample contains 285 or 286 images per shared class. "
              "Self classes are 0-9 and A-Z; public shared classes are 1-9 and A-Z. No public classes are dropped. "
              "class_mapping.csv stores the common model indices and per-class sample counts. "
              "Class 0 remains a model output but has no public true examples. Predictions into 0 count as errors and are retained "
              "in the 36x36 confusion matrix. Macro-F1 averages the 35 public-supported classes. "
              "Per-class accuracy is correct predictions divided by that TRUE class's image count (recall); class 0 has blank accuracy. "
              "Accuracy and macro_f1 in results.csv are fractions in [0,1]. No own-to-public accuracy drop is defined because no own test exists.", "",
              "Exact duplicate grouping does not establish independence from near duplicates, sessions, or signers. "
              "Public folder-name mapping does not by itself verify every gesture convention. These are fixed-seed results with no confidence intervals.", ""]
    if results:
        lines += ["## Measured public results", "", "| Model | Training noise | Accuracy | Macro-F1 |", "| --- | ---: | ---: | ---: |"]
        for row in results:
            lines.append(f"| {row['model']} | {row['noise_level']}% | {100*row['accuracy']:.2f}% | {row['macro_f1']:.4f} |")
        lines.append("")
    lines += ["## Artifacts", "",
              "- results.csv: six public-only metric rows.",
              "- noise_summary.csv; manifests/train_noise_*.csv; targets.npz: exact training targets and actual corruption rates.",
              "- manifests/cv_folds.csv; cv_fold_audit.json; svm_cv_results.csv; svm_selection.json: training-only grouped CV.",
              "- models/: three final SVM pipelines, three final CNN weights, fit evidence and resumable CNN progress.",
              "- predictions/: all 10,000 per-image predictions per model/noise level and common file-list fingerprints.",
              "- per_class/: per-class public accuracy and support for every run.",
              "- confusion_matrices/: six PNGs and numeric matrices with fixed class order.",
              "- plots/: combined and per-model public accuracy versus training-label noise.",
              "- history/: assigned-label training diagnostics, not held-out accuracy.",
              "- verification.json: artifact/label/group/metric checks and saved-model prediction checks.",
              "- cache/, preparation.json, experiment_config.json, environment.json, source_code/: reproducibility artifacts.", ""]
    with atomic_stream(output / "README.md", "w") as stream:
        stream.write("\n".join(lines))


def verify(output, config, data):
    rows = read_csv(output / "results.csv")
    if len(rows) != 6 or {(r["model"], int(r["noise_level"])) for r in rows} != {(m, n) for m in ("SVM", "CNN") for n in LEVELS}:
        raise ValueError("Expected exactly six public-only results")
    manifest_hash = sha256(output / "manifests" / "public_test_files.csv")
    y = np.array([r["class_index"] for r in data["public_rows"]], dtype=int)
    classes = data["classes"]
    checks = []
    for level in LEVELS:
        targets = data["targets"][level]
        changed = targets != data["y_clean"]
        assert int(changed.sum()) == round(len(targets) * level / 100)
        for group in set(data["groups"]):
            assert len(set(targets[data["groups"] == group])) == 1
    changed10 = data["targets"][10] != data["y_clean"]
    assert np.array_equal(data["targets"][10][changed10], data["targets"][20][changed10])
    for training, held_out in data["folds"]:
        assert not (set(data["groups"][training]) & set(data["groups"][held_out]))
    public_images, public_hash = input_cache(output, "public_10000", [{**r, "allowed_folder": "Download data"} for r in data["public_rows"]])
    public_hog = hog_cache(output, "public_10000", public_images, public_hash)
    # A fixed subset checks deserialization/inference independently without repeating all expensive SVM predictions.
    probe = np.linspace(0, len(y) - 1, 100, dtype=int)
    for result in rows:
        model_name, level = result["model"], int(result["noise_level"])
        stem = f"{model_name.lower()}_noise_{level}"
        predictions = read_csv(output / "predictions" / f"{stem}.csv")
        assert [r["image_path"] for r in predictions] == [r["image_path"] for r in data["public_rows"]]
        assert [r["original_label"] for r in predictions] == [r["original_label"] for r in data["public_rows"]]
        predicted = np.array([classes.index(r["predicted_label"]) for r in predictions])
        assert [int(r["correct"]) for r in predictions] == (predicted == y).astype(int).tolist()
        accuracy, f1, matrix, per_class = test_metrics(y, predicted, data["shared_indices"], classes)
        assert abs(accuracy - float(result["accuracy"])) < 1e-12 and abs(f1 - float(result["macro_f1"])) < 1e-12
        with np.load(output / "confusion_matrices" / f"{stem}.npz", allow_pickle=False) as archive:
            assert np.array_equal(matrix, archive["counts"]) and list(archive["classes"]) == classes
        stored_per_class = read_csv(output / "per_class" / f"{stem}.csv")
        for actual, stored in zip(per_class, stored_per_class):
            assert actual["class_name"] == stored["class_name"]
            assert actual["public_test_images"] == int(stored["public_test_images"])
            assert actual["correct"] == int(stored["correct"])
            if actual["public_supported"]:
                assert abs(actual["per_class_accuracy"] - float(stored["per_class_accuracy"])) < 1e-12
            else:
                assert stored["per_class_accuracy"] == ""
        evidence = json.loads((output / "predictions" / f"{stem}_evidence.json").read_text())
        assert evidence["public_manifest_sha256"] == manifest_hash and evidence["predictions_sha256"] == digest(predicted)
        path = output / "models" / f"{stem}.{'joblib' if model_name == 'SVM' else 'pt'}"
        assert evidence["model_sha256"] == sha256(path)
        expected_evidence = common_evidence(output, config, data, level)
        if model_name == "SVM":
            saved = joblib.load(path)
            assert saved["evidence"] == {**expected_evidence, **saved["fit"]}
            assert saved["pipeline"]["scaler"].n_samples_seen_ == 2160
            assert saved["pipeline"]["svc"].shape_fit_[0] == 2160
            selected = json.loads((output / "svm_selection.json").read_text())
            assert saved["pipeline"]["svc"].C == selected["C"] and saved["pipeline"]["svc"].gamma == selected["gamma"]
            reproduced = predict_svm(saved["pipeline"], public_hog[probe])
        else:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            assert saved["evidence"] == expected_evidence and saved["epochs_completed"] == config["epochs"]
            history = read_csv(output / "history" / f"cnn_noise_{level}.csv")
            assert len(history) == config["epochs"] and all(int(r["training_files_seen"]) == 2160 for r in history)
            model = SmallCNN(len(classes))
            model.load_state_dict(saved["state_dict"])
            reproduced = predict_cnn(model, public_images[probe])
        assert np.array_equal(reproduced, predicted[probe])
        checks.append(dict(model=model_name, noise_level=level, metrics_recomputed=True, per_class_metrics_recomputed=True,
                           confusion_matrix_recomputed=True, same_public_file_list=True, saved_model_probe_images=len(probe),
                           saved_model_probe_predictions_match=True, training_targets_and_settings_match=True))
    for path, expected in json.loads((output / "preparation.json").read_text())["source_metadata_sha256"].items():
        assert sha256(ROOT / path) == expected, "Original metadata was modified"
    report = dict(status="passed", training_files=2160, unique_training_groups=1309, exact_noise_counts=[0, 216, 432],
                  duplicate_labels_consistent=True, nested_noise_assignments=True, cv_group_crossings=0,
                  public_file_count=len(y), public_manifest_sha256=manifest_hash, public_used_for_training=False,
                  no_own_test_accuracy=True, checks=checks)
    write_json(output / "verification.json", report)
    print("VERIFICATION PASSED: six result sets, exact noise, grouped CV, shared public files, saved-model probes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=("all", "prepare", "train", "evaluate", "verify"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    protected = [ROOT / name for name in ("data", "Download data", "Preprocessed_Data_Final", "Label_Noise_Experiments", "Feature_Inputs", "src", "tests", "Experiment", ".git", ".codex", ".agents")]
    if output == ROOT or not output.is_relative_to(ROOT) or any(output.is_relative_to(p.resolve()) for p in protected):
        parser.error("Output must be a separate, unprotected folder inside the workspace")
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.use_deterministic_algorithms(True)
    config = dict(schema=1, seed=args.seed, epochs=args.epochs, threads=args.threads, public_sample_size=10000,
                  preprocessing=PREPROCESSING, hog=HOG_SETTINGS, svm_grid=GRID, cnn=CNN_SETTINGS,
                  training_files=2160, grouped_cv_folds=5, public_training=False, pretrained=False,
                  code_sha256=sha256(Path(__file__)), inspection_catalog_sha256=sha256(ROOT / "results/inspection/source_catalog.csv"))
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / "experiment_config.json"
    if configuration_path.exists():
        if not args.resume:
            parser.error("Existing experiment: use --resume or choose a fresh --output")
        if json.loads(configuration_path.read_text()) != config:
            parser.error("Configuration/code changed; use a fresh output directory")
    else:
        write_json(configuration_path, config)
        packages = {}
        for name in ("numpy", "pillow", "opencv-python", "opencv-python-headless", "opencv-contrib-python", "scikit-learn", "torch", "matplotlib", "joblib", "threadpoolctl"):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        write_json(output / "environment.json", dict(python=platform.python_version(), platform=platform.platform(),
                   packages=packages, cuda_available=torch.cuda.is_available(), cpu_threads=args.threads, flush_denormal=True))
        with atomic_stream(output / "source_code" / Path(__file__).name, "w") as stream:
            stream.write(Path(__file__).read_text(encoding="utf-8"))
    with threadpool_limits(limits=args.threads):
        data = prepare(output, config)
        write_readme(output, config, data)
        if args.phase in ("all", "train"):
            features = hog_cache(output, "self", data["images"], data["input_hash"])
            train_svms(output, config, data, features)
            train_cnns(output, config, data)
        if args.phase in ("all", "evaluate"):
            evaluate(output, config, data)
        if args.phase in ("all", "verify"):
            verify(output, config, data)


if __name__ == "__main__":
    main()
