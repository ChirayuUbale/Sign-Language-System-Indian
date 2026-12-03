"""Replay the six saved local holdout models and audit their reported scores."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import train_label_noise_models as training  # noqa: E402

BASE = ROOT / "results/local_holdout_evaluation"
SOURCE = ROOT / "results/bovw_linear_cnn_training"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    records = sorted(read_csv(SOURCE / "manifests/train_noise_0.csv"), key=lambda row: row["sample_id"])
    split = {row["sample_id"]: row for row in read_csv(BASE / "holdout/split.csv")}
    catalog = {row["sample_id"]: row for row in read_csv(ROOT / "results/inspection/source_catalog.csv")}
    if len(records) != 2160 or len(split) != 2160:
        raise ValueError("Unexpected local sample count")
    for row in records:
        if row["original_label"] != catalog[row["sample_id"]]["original_label"]:
            raise ValueError("Local label differs from the independent catalog")
        actual_hash = hashlib.sha256((ROOT / row["image_path"]).read_bytes()).hexdigest()
        if actual_hash != row["image_file_sha256"]:
            raise ValueError("Local source feature image changed")

    classes = sorted({row["original_label"] for row in records})
    test_idx = [i for i, row in enumerate(records) if split[row["sample_id"]]["split"] == "test"]
    train_idx = [i for i, row in enumerate(records) if split[row["sample_id"]]["split"] == "train"]
    if len(test_idx) != 439 or len(train_idx) != 1721 or len(classes) != 36:
        raise ValueError("Unexpected local split")
    with np.load(SOURCE / "cache/training_features.npz", allow_pickle=False) as archive:
        images = archive["images"]
        pairs = training.unpack_descriptors(archive, len(records))
    groups = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    if any(group != records[i]["group_sha256"] or group != split[records[i]["sample_id"]]["group_sha256"]
           for i, group in enumerate(groups)):
        raise ValueError("Local feature groups do not match the split")
    if set(groups[i] for i in test_idx) & set(groups[i] for i in train_idx):
        raise ValueError("An identical feature group crosses the split")
    if {records[i]["original_label"] for i in test_idx} != set(classes):
        raise ValueError("Test split is missing a class")

    torch.set_num_threads(4)
    torch.set_flush_denormal(True)
    vocabulary_path = BASE / "holdout/models/vocabulary.joblib"
    vocabulary = training.io.joblib.load(vocabulary_path)
    vocabulary_hash = hashlib.sha256(vocabulary_path.read_bytes()).hexdigest()
    audit, unique_metrics = [], []
    with threadpool_limits(limits=4):
        features = training.encode_bovw(pairs, vocabulary, test_idx)
        for stem in ("bovw_linear_svm", "cnn"):
            for level in (0, 10, 20):
                if stem == "cnn":
                    saved = torch.load(BASE / f"holdout/models/cnn_noise_{level}.pt", map_location="cpu", weights_only=True)
                    if saved["classes"] != classes:
                        raise ValueError("CNN class mapping changed")
                    model = training.NoiseCNN(len(classes))
                    model.load_state_dict(saved["state_dict"])
                    model.eval()
                    predictions = []
                    with torch.inference_mode():
                        for start in range(0, len(test_idx), 128):
                            batch = torch.from_numpy(images[test_idx[start:start + 128]]).permute(0, 3, 1, 2).float() / 255
                            predictions.extend(model(batch).argmax(dim=1).tolist())
                else:
                    saved = training.io.joblib.load(BASE / f"holdout/models/bovw_linear_svm_noise_{level}.joblib")
                    if saved["classes"] != classes or saved["vocabulary_sha256"] != vocabulary_hash:
                        raise ValueError("SVM class mapping or vocabulary changed")
                    predictions = saved["classifier"].predict(features).tolist()

                saved_predictions = {row["sample_id"]: row for row in
                                     read_csv(BASE / f"holdout/predictions/{stem}_noise_{level}.csv")}
                if len(saved_predictions) != len(test_idx):
                    raise ValueError("Missing or duplicate saved predictions")
                unique, truth = {}, []
                for index, prediction in zip(test_idx, predictions):
                    row = records[index]
                    actual = row["original_label"]
                    predicted = classes[int(prediction)]
                    reference = saved_predictions[row["sample_id"]]
                    if (reference["original_label"] != actual or reference["predicted_label"] != predicted
                            or int(reference["correct"]) != int(actual == predicted)):
                        raise ValueError("Checkpoint inference differs from recorded prediction")
                    pair = (actual, predicted)
                    if groups[index] in unique and unique[groups[index]] != pair:
                        raise ValueError("Identical test features have inconsistent labels or predictions")
                    unique[groups[index]] = pair
                    truth.append(classes.index(actual))
                n_correct = sum(a == b for a, b in zip(truth, predictions))
                unique_correct = sum(a == b for a, b in unique.values())
                model_name = "CNN" if stem == "cnn" else "BoVW + linear SVM"
                audit.append(dict(model=model_name, noise_level=level, sample_correct=n_correct,
                                  samples=len(test_idx), accuracy=float(accuracy_score(truth, predictions)),
                                  checkpoint_predictions_reproduced=True))
                unique_metrics.append(dict(model=model_name, noise_level=level, unique_groups=len(unique),
                                           correct=unique_correct, accuracy=unique_correct / len(unique)))
                print(f"{model_name} noise {level}: {n_correct}/{len(test_idx)}; "
                      f"{unique_correct}/{len(unique)} unique groups; replay passed", flush=True)

    expected = {(row["model"], int(row["noise_level"])): row for row in read_csv(BASE / "holdout/metrics.csv")}
    if len(expected) != 6:
        raise ValueError("Incomplete result table")
    for result in audit:
        record = expected[(result["model"], result["noise_level"])]
        if int(record["correct"]) != result["sample_correct"] or abs(float(record["accuracy"]) - result["accuracy"]) > 1e-12:
            raise ValueError("Reported metric differs from replayed predictions")
    with (BASE / "holdout/unique_group_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(unique_metrics[0]))
        writer.writeheader()
        writer.writerows(unique_metrics)
    verification = dict(status="passed", local_feature_files_verified=len(records), training_images=len(train_idx),
                        test_images=len(test_idx), duplicate_group_crossings=0,
                        unique_test_feature_groups=len(set(groups[i] for i in test_idx)), model_replays=audit)
    (BASE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print("Verification passed for all six saved evaluation models.", flush=True)


if __name__ == "__main__":
    main()
