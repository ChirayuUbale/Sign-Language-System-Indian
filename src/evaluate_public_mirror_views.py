"""Exploratory original-plus-mirror inference on the frozen public test set.

The same two views are used for every image, independent of its label. This is
an additional inference method, not a modification of the saved models or the
primary, unaugmented test score.
"""

from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from . import evaluate_public_pose_matched as evaluation
from . import feature_image_inputs as recipe
from . import prepare_public_test_sample as preparation
from . import train_label_noise_models as trained

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/public_pose_matched_432"
OUTPUT = PUBLIC / "mirror_exploration"
SOURCE = ROOT / "results/bovw_linear_cnn_training"


def probabilities(model, images):
    chunks = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            data = np.ascontiguousarray(images[start:start + 128])
            batch = torch.from_numpy(data).permute(0, 3, 1, 2).float().div(255)
            chunks.append(torch.softmax(model(batch), dim=1).numpy())
    return np.concatenate(chunks)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((PUBLIC / "configuration.json").read_text(encoding="utf-8"))
    selected = evaluation.read_csv(PUBLIC / "selection/test_manifest.csv")
    records = evaluation.read_csv(PUBLIC / "preparation/processed_public_test.csv")
    if len(selected) != 432 or [r["image_path"] for r in selected] != [r["image_path"] for r in records]:
        raise ValueError("Frozen public selection is missing or changed")
    original_images, mirrored_images, original_pairs, mirrored_pairs = [], [], [], []
    surf = trained.local_surf()
    for index, row in enumerate(records, 1):
        path = ROOT / row["feature_image_path"]
        if evaluation.sha256(path) != row["feature_png_sha256"]:
            raise ValueError("Prepared input changed")
        payload = path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        original = recipe.feature_array(payload)
        original_images.append(original)
        mirrored_images.append(np.ascontiguousarray(original[:, ::-1, :]))
        with np.load(ROOT / row["descriptor_path"], allow_pickle=False) as saved:
            original_pairs.append((saved["heatmap"], saved["skeleton"]))
        mirrored_pairs.append(tuple(surf.surf(np.ascontiguousarray(bgr[:, ::-1, channel]),
                                              **preparation.SURF_OPTIONS).astype(np.float32)
                                    for channel in (2, 1)))
        if index % 108 == 0:
            print(f"MIRROR FEATURES: {index}/{len(records)}", flush=True)
    original_images = np.stack(original_images)
    mirrored_images = np.stack(mirrored_images)
    truth = np.array([evaluation.ALL_CLASSES.index(r["original_label"]) for r in records], dtype=np.int64)
    included = [evaluation.ALL_CLASSES.index(label) for label in evaluation.ELIGIBLE]
    result_rows = []
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    vocab = trained.io.joblib.load(SOURCE / "models/bovw_vocabulary.joblib")
    with threadpool_limits(limits=4):
        original_features = trained.encode_bovw(original_pairs, vocab)
        mirrored_features = trained.encode_bovw(mirrored_pairs, vocab)
        for name, stem in (("BoVW + linear SVM", "bovw_linear_svm"), ("CNN", "cnn")):
            for level in evaluation.LEVELS:
                name_suffix = "pt" if stem == "cnn" else "joblib"
                path = SOURCE / f"models/{stem}_noise_{level}.{name_suffix}"
                if evaluation.sha256(path) != config["source_hashes"][f"models/{path.name}"]:
                    raise ValueError("Original checkpoint changed")
                if stem == "cnn":
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if saved["classes"] != evaluation.ALL_CLASSES:
                        raise ValueError("CNN class mapping changed")
                    model = trained.NoiseCNN(len(evaluation.ALL_CLASSES))
                    model.load_state_dict(saved["state_dict"])
                    original_scores = probabilities(model, original_images)
                    mirror_scores = probabilities(model, mirrored_images)
                else:
                    saved = trained.io.joblib.load(path)
                    model = saved["classifier"]
                    if saved["classes"] != evaluation.ALL_CLASSES or not np.array_equal(model.classes_, np.arange(36)):
                        raise ValueError("SVM output class mapping changed")
                    original_scores = model.decision_function(original_features)
                    mirror_scores = model.decision_function(mirrored_features)
                baseline = original_scores.argmax(axis=1)
                predicted = ((original_scores + mirror_scores) / 2).argmax(axis=1)
                recorded = evaluation.read_csv(PUBLIC / f"predictions/{stem}_noise_{level}.csv")
                if [evaluation.ALL_CLASSES[int(value)] for value in baseline] != [row["predicted_label"] for row in recorded]:
                    raise ValueError("Unaugmented predictions failed to replay")
                matrix = confusion_matrix(truth, predicted, labels=np.arange(36))
                predictions = [dict(image_path=row["image_path"], true_label=row["original_label"],
                                    baseline_label=evaluation.ALL_CLASSES[int(base)],
                                    mirror_averaged_label=evaluation.ALL_CLASSES[int(pred)],
                                    baseline_correct=int(base == target), mirror_averaged_correct=int(pred == target))
                               for row, target, base, pred in zip(records, truth, baseline, predicted)]
                evaluation.write_csv(OUTPUT / f"predictions/{stem}_noise_{level}.csv", predictions)
                evaluation.write_csv(OUTPUT / f"per_class/{stem}_noise_{level}.csv", [
                    dict(sign=label, test_images=int(matrix[i].sum()), correct=int(matrix[i, i]),
                         accuracy=float(matrix[i, i] / matrix[i].sum()))
                    for label, i in zip(evaluation.ELIGIBLE, included)])
                result_rows.append(dict(model=name, noise_level=level, test_images=len(records),
                                        baseline_correct=int(np.count_nonzero(baseline == truth)),
                                        baseline_accuracy=float(accuracy_score(truth, baseline)),
                                        mirror_averaged_correct=int(np.count_nonzero(predicted == truth)),
                                        mirror_averaged_accuracy=float(accuracy_score(truth, predicted)),
                                        mirror_averaged_macro_f1=float(f1_score(truth, predicted, labels=included, average="macro", zero_division=0))))
                print(f"MIRROR {name} {level}%: {result_rows[-1]['mirror_averaged_correct']}/432 "
                      f"({result_rows[-1]['mirror_averaged_accuracy']:.2%}); "
                      f"baseline={result_rows[-1]['baseline_accuracy']:.2%}", flush=True)
    evaluation.write_csv(OUTPUT / "metrics.csv", result_rows)
    for name, digest in config["source_hashes"].items():
        if evaluation.sha256(SOURCE / name) != digest:
            raise ValueError("Saved model or vocabulary changed during mirror evaluation")
    evaluation.write_json(OUTPUT / "verification.json", dict(status="passed", test_images=432,
                          models=6, original_predictions_replayed=True, same_views_for_every_image=True,
                          model_hashes_unchanged=True, selection_changed=False,
                          notes="Exploratory method added after examining primary results; not an independent benchmark."))
    table = "\n".join(f"| {r['model']} | {r['noise_level']}% | {100*r['baseline_accuracy']:.2f}% | {100*r['mirror_averaged_accuracy']:.2f}% |" for r in result_rows)
    (OUTPUT / "README.md").write_text(f'''# Exploratory mirror-aware inference

The frozen 432-image public test set and six original checkpoints are unchanged.
Each image receives two views: its feature image as prepared and a horizontal
mirror of that feature image. The CNN averages the two softmax probability
vectors; the SVM recomputes SURF descriptors for the mirrored feature image and
averages the two decision-score vectors. The same views and averaging rule are
used for every image without using its true label for inference.

This was added after examining the primary results to investigate the requested
symmetry behavior. It is exploratory, not an independent estimate, and remains
subject to the pose-matched selection limitations described in the parent folder.

| Model | Label noise | Original only | Original + mirror |
| --- | --- | --- | --- |
{table}

Prediction records and per-sign results are saved under this folder. The
unmodified primary results remain in `../metrics.csv`.
''', encoding="utf-8")
    print("MIRROR EXPLORATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
