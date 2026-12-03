"""Evaluate the latest models and duplicate-separated local-data refits.

The latest checkpoints used every self-collected image in training. The former
test folder is therefore evaluated only as an in-sample diagnostic. Independent
refits are fitted on a separate duplicate-group split and scored against clean
labels. Hyperparameters were selected previously using the full local dataset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from . import label_noise_baselines as io
from . import train_label_noise_models as training
from .prepare_public_test_sample import SURF_OPTIONS


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bovw_linear_cnn_training"
DEFAULT_OUTPUT = ROOT / "results/local_holdout_evaluation"
SPLIT_SEED = 73
FOLDS = 5


def read_data():
    manifests = {
        level: sorted(io.read_csv(SOURCE / f"manifests/train_noise_{level}.csv"),
                      key=lambda row: row["sample_id"])
        for level in io.LEVELS
    }
    rows = manifests[0]
    ids = [row["sample_id"] for row in rows]
    classes = sorted({row["original_label"] for row in rows})
    if len(ids) != 2160 or len(set(ids)) != 2160 or len(classes) != 36:
        raise ValueError("Unexpected local training identities or classes")
    if any([row["sample_id"] for row in manifests[level]] != ids for level in io.LEVELS):
        raise ValueError("Noise manifests do not use the same ordered samples")
    labels = {label: index for index, label in enumerate(classes)}
    clean = np.array([labels[row["original_label"]] for row in rows], dtype=np.int64)
    targets = {}
    for level in io.LEVELS:
        records = manifests[level]
        if any(a["original_label"] != b["original_label"] or a["group_sha256"] != b["group_sha256"]
               for a, b in zip(rows, records)):
            raise ValueError("Noise manifests disagree on sample identity")
        targets[level] = np.array([labels[row["assigned_label"]] for row in records], dtype=np.int64)
        if int(np.count_nonzero(targets[level] != clean)) != round(len(rows) * level / 100):
            raise ValueError("Unexpected full-dataset label noise")

    with np.load(SOURCE / "cache/training_features.npz", allow_pickle=False) as saved:
        signature = io.digest(dict(ids=ids, hashes=[row["image_file_sha256"] for row in rows],
                                   surf=SURF_OPTIONS))
        if saved["signature"].item() != signature:
            raise ValueError("Feature cache does not match the training manifest")
        images = saved["images"]
        pairs = training.unpack_descriptors(saved, len(rows))
    if images.shape != (2160, 64, 64, 2):
        raise ValueError("Unexpected CNN feature shape")
    groups = np.array([hashlib.sha256(image.tobytes()).hexdigest() for image in images])
    if not np.array_equal(groups, np.array([row["group_sha256"] for row in rows])):
        raise ValueError("Cached feature groups do not match the training manifest")
    evidence = json.loads((SOURCE / "models/cnn_noise_0_evidence.json").read_text(encoding="utf-8"))
    if io.digest(images) != evidence["training_input_sha256"]:
        raise ValueError("Cached CNN inputs do not match the saved checkpoint evidence")
    with np.load(SOURCE / "cache/training_bovw.npz", allow_pickle=False) as saved:
        if list(saved["sample_ids"]) != ids:
            raise ValueError("Saved BoVW inputs are not aligned with the local manifest")
        full_bovw = saved["features"]
    return dict(rows=rows, ids=ids, classes=classes, images=images, pairs=pairs, groups=groups,
                clean=clean, targets=targets, full_bovw=full_bovw)


def save_predictions(output, name, level, data, indices, predicted):
    rows = []
    for index, prediction in zip(indices, predicted):
        record = data["rows"][index]
        rows.append(dict(sample_id=record["sample_id"], signer=record["sample_id"].split("/")[0],
                         group_sha256=record["group_sha256"], original_label=record["original_label"],
                         predicted_label=data["classes"][int(prediction)],
                         correct=int(prediction == data["clean"][index])))
    io.write_csv(output / f"predictions/{name}_noise_{level}.csv", rows)
    labels = np.arange(len(data["classes"]))
    matrix = confusion_matrix(data["clean"][indices], predicted, labels=labels)
    io.write_csv(output / f"per_class/{name}_noise_{level}.csv", [
        dict(sign=label, samples=int(matrix[i].sum()), correct=int(matrix[i, i]),
             recall=float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else "")
        for i, label in enumerate(data["classes"])
    ])
    io.save_npz(output / f"confusion_matrices/{name}_noise_{level}.npz",
                classes=np.array(data["classes"]), matrix=matrix)
    return dict(model="CNN" if name == "cnn" else "BoVW + linear SVM", noise_level=level,
                samples=len(indices), correct=int(np.count_nonzero(predicted == data["clean"][indices])),
                accuracy=float(accuracy_score(data["clean"][indices], predicted)),
                macro_f1=float(f1_score(data["clean"][indices], predicted, labels=labels, average="macro")))


def score_original_models(output, data):
    old_test = io.read_csv(ROOT / "Label_Noise_Experiments/test_clean.csv")
    old_ids = {row["sample_id"] for row in old_test}
    if len(old_test) != 648 or len(old_ids) != 648:
        raise ValueError("Unexpected former local test manifest")
    indices = np.array([i for i, sample_id in enumerate(data["ids"]) if sample_id in old_ids])
    if len(indices) != 648 or any(data["rows"][i]["former_split"] != "test" for i in indices):
        raise ValueError("Former test IDs are missing from the current training manifest")
    results = []
    for name in ("bovw_linear_svm", "cnn"):
        for level in io.LEVELS:
            if name == "cnn":
                saved = torch.load(SOURCE / f"models/cnn_noise_{level}.pt", map_location="cpu", weights_only=True)
                if saved["classes"] != data["classes"]:
                    raise ValueError("CNN class mapping changed")
                model = training.NoiseCNN(len(data["classes"]))
                model.load_state_dict(saved["state_dict"])
                predicted = training.predict_cnn(model, data["images"][indices])
            else:
                saved = io.joblib.load(SOURCE / f"models/{name}_noise_{level}.joblib")
                if saved["classes"] != data["classes"]:
                    raise ValueError("SVM class mapping changed")
                predicted = saved["classifier"].predict(data["full_bovw"][indices])
            old_predictions = {row["sample_id"]: row["predicted_label"] for row in
                               io.read_csv(SOURCE / f"training_predictions/{name}_noise_{level}.csv")}
            if any(data["classes"][int(p)] != old_predictions[data["ids"][i]]
                   for i, p in zip(indices, predicted)):
                raise ValueError("Original checkpoint predictions do not reproduce recorded predictions")
            result = save_predictions(output / "former_test_in_sample", name, level, data, indices, predicted)
            result.update(scope="in_sample_former_test_folder", training_overlap=len(indices))
            results.append(result)
            print(f"ORIGINAL {result['model']} {level}%: {result['correct']}/{len(indices)} "
                  f"({result['accuracy']:.2%}); all samples were in training", flush=True)
    io.write_csv(output / "former_test_in_sample/metrics.csv", results)
    return results


def evaluate_holdout(output, config, data):
    train_idx, test_idx = io.build_folds(data["clean"], data["groups"], SPLIT_SEED, n_splits=FOLDS)[0]
    overlap = set(data["groups"][train_idx]) & set(data["groups"][test_idx])
    if overlap or set(train_idx) & set(test_idx) or len(train_idx) + len(test_idx) != len(data["ids"]):
        raise ValueError("Holdout split is not disjoint")
    test_set = set(test_idx)
    io.write_csv(output / "holdout/split.csv", [
        dict(sample_id=row["sample_id"], signer=row["sample_id"].split("/")[0],
             original_label=row["original_label"], group_sha256=data["groups"][i],
             split="test" if i in test_set else "train")
        for i, row in enumerate(data["rows"])
    ])
    noise_counts = {str(level): int(np.count_nonzero(data["targets"][level][train_idx] != data["clean"][train_idx]))
                    for level in io.LEVELS}
    audit = dict(training_images=len(train_idx), test_images=len(test_idx), classes=len(data["classes"]),
                 training_groups=len(set(data["groups"][train_idx])), test_groups=len(set(data["groups"][test_idx])),
                 duplicate_group_crossings=len(overlap), split_seed=SPLIT_SEED,
                 training_noisy_labels=noise_counts,
                 train_signers=sorted({data["ids"][i].split("/")[0] for i in train_idx}),
                 test_signers=sorted({data["ids"][i].split("/")[0] for i in test_idx}),
                 original_models_used_all_local_images=True, public_images_used=False,
                 selection_limitation="CNN epochs and SVM settings were chosen in the previous full-local-data run; "
                                      "this split did not independently select hyperparameters.")
    io.write_json(output / "holdout/split_audit.json", audit)
    print(f"HOLDOUT SPLIT: {len(train_idx)} train / {len(test_idx)} test; "
          f"{len(overlap)} matching feature-image groups; all 36 classes", flush=True)

    selection = json.loads((SOURCE / "bovw_selection.json").read_text(encoding="utf-8"))
    epochs = json.loads((SOURCE / "cnn_selection.json").read_text(encoding="utf-8"))["selected_epochs"]
    vocab_path = output / "holdout/models/vocabulary.joblib"
    if vocab_path.exists():
        vocabulary = io.joblib.load(vocab_path)
    else:
        vocabulary = training.fit_vocabulary(data["pairs"], train_idx, selection["words"], config["seed"])
        io.save_joblib(vocab_path, vocabulary)
    features = training.encode_bovw(data["pairs"], vocabulary)
    print(f"HOLDOUT BoVW vocabulary: fit on {len(train_idx)} training images only", flush=True)

    results = []
    for level in io.LEVELS:
        path = output / f"holdout/models/bovw_linear_svm_noise_{level}.joblib"
        if path.exists():
            classifier = io.joblib.load(path)["classifier"]
        else:
            classifier = training.fit_linear_svm(features[train_idx], data["targets"][level][train_idx],
                                                 selection["C"], config["seed"])
            io.save_joblib(path, dict(classifier=classifier, classes=data["classes"],
                                      vocabulary_sha256=io.sha256(vocab_path)))
        predicted = classifier.predict(features[test_idx])
        result = save_predictions(output / "holdout", "bovw_linear_svm", level, data, test_idx, predicted)
        result.update(train_images=len(train_idx), noisy_train_labels=noise_counts[str(level)])
        results.append(result)
        io.write_csv(output / "holdout/metrics.csv", results)
        print(f"HOLDOUT SVM {level}%: {result['correct']}/{len(test_idx)} ({result['accuracy']:.2%})", flush=True)

    for level in io.LEVELS:
        path = output / f"holdout/models/cnn_noise_{level}.pt"
        model = training.NoiseCNN(len(data["classes"]))
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["state_dict"])
        else:
            model, history, _, _ = training.run_cnn_epochs(output / "holdout", config, data, train_idx,
                                                           data["targets"][level], epochs, f"noise_{level}")
            io.save_torch(path, dict(state_dict=model.state_dict(), classes=data["classes"],
                                     epochs_completed=len(history), split_seed=SPLIT_SEED))
        predicted = training.predict_cnn(model, data["images"][test_idx])
        result = save_predictions(output / "holdout", "cnn", level, data, test_idx, predicted)
        result.update(train_images=len(train_idx), noisy_train_labels=noise_counts[str(level)])
        results.append(result)
        io.write_csv(output / "holdout/metrics.csv", results)
        print(f"HOLDOUT CNN {level}%: {result['correct']}/{len(test_idx)} ({result['accuracy']:.2%})", flush=True)
    io.write_json(output / "run_status.json", dict(status="complete", original_models_scored=6,
                  holdout_models_evaluated=6, training_images=len(train_idx), test_images=len(test_idx)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()) or output in (ROOT / "results", SOURCE):
        parser.error("Use a separate run folder under results")
    config = json.loads((SOURCE / "experiment_config.json").read_text(encoding="utf-8"))
    run_config = dict(split_seed=SPLIT_SEED, folds=FOLDS, source_config_sha256=io.sha256(SOURCE / "experiment_config.json"),
                      source_cache_sha256=io.sha256(SOURCE / "cache/training_features.npz"),
                      script_sha256=io.sha256(Path(__file__)))
    config_path = output / "evaluation_config.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text(encoding="utf-8")) != run_config:
            parser.error("Existing run requires --resume and identical evaluation inputs")
    else:
        io.write_json(config_path, run_config)
    cv2.setNumThreads(1)
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=config["threads"]):
        data = read_data()
        score_original_models(output, data)
        evaluate_holdout(output, config, data)


if __name__ == "__main__":
    main()
