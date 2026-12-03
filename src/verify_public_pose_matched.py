"""Independently replay the selected public and original local model outputs."""

from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from . import evaluate_public_pose_matched as run
from . import feature_image_inputs as recipe
from . import pose_similarity
from . import prepare_public_test_sample as preparation
from . import train_label_noise_models as trained

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/public_pose_matched_432"
SOURCE = ROOT / "results/bovw_linear_cnn_training"


def bbox_summary(images):
    heights, widths = [], []
    missing = 0
    for image in images:
        y, x = np.nonzero(image[:, :, 1])
        if not len(x):
            missing += 1
            continue
        heights.append((int(y.max()) - int(y.min()) + 1) / image.shape[0])
        widths.append((int(x.max()) - int(x.min()) + 1) / image.shape[1])
    return dict(images=len(images), images_without_skeleton=missing,
                median_skeleton_height_fraction=float(np.median(heights)),
                median_skeleton_width_fraction=float(np.median(widths)))


def main():
    config = json.loads((OUTPUT / "configuration.json").read_text(encoding="utf-8"))
    selected = run.read_csv(OUTPUT / "selection/test_manifest.csv")
    audited = run.read_csv(OUTPUT / "selection/candidate_audit.csv")
    processed = run.read_csv(OUTPUT / "preparation/processed_public_test.csv")
    metrics = {(row["model"], int(row["noise_level"])): row for row in run.read_csv(OUTPUT / "metrics.csv")}
    quotas = pose_similarity.balanced_quotas(run.ELIGIBLE, 432, config["seed"])
    chosen = pose_similarity.choose_matches(audited, quotas)
    if [row["image_path"] for row in chosen] != [row["image_path"] for row in selected]:
        raise ValueError("Frozen selection does not follow the recorded pre-prediction rankings")
    expected_pool = run.choose_candidate_pool(config["seed"], config["candidates_per_class"])
    if [row["image_path"] for row in expected_pool] != [row["image_path"] for row in audited]:
        raise ValueError("Candidate audit does not match the seeded pool")
    summary = json.loads((OUTPUT / "selection/summary.json").read_text(encoding="utf-8"))
    if summary["selection_manifest_sha256"] != run.sha256(OUTPUT / "selection/test_manifest.csv"):
        raise ValueError("Frozen selection hash changed")
    if len(selected) != 432 or len(processed) != 432 or len(metrics) != 6:
        raise ValueError("Missing test inputs or models")
    if [row["image_path"] for row in selected] != [row["image_path"] for row in processed]:
        raise ValueError("Prepared images do not match the frozen selection")
    if set(row["original_label"] for row in selected) != set(run.ELIGIBLE):
        raise ValueError("Unexpected sign included or omitted")
    for path, digest in config["source_hashes"].items():
        if run.sha256(SOURCE / path) != digest:
            raise ValueError("Original saved checkpoint changed")

    images, descriptors, recomputed_descriptors = [], [], 0
    surf = trained.local_surf()
    seen = set()
    for selected_row, row in zip(selected, processed):
        if run.sha256(ROOT / row["image_path"]) != selected_row["file_sha256"]:
            raise ValueError("Selected downloaded source changed")
        png_path = ROOT / row["feature_image_path"]
        if run.sha256(png_path) != row["feature_png_sha256"]:
            raise ValueError("Prepared image hash mismatch")
        png = png_path.read_bytes()
        images.append(recipe.feature_array(png))
        with np.load(ROOT / row["descriptor_path"], allow_pickle=False) as archive:
            pair = (archive["heatmap"], archive["skeleton"])
            if any(array.ndim != 2 or array.shape[1] != 64 or not np.isfinite(array).all() for array in pair):
                raise ValueError("Invalid saved SURF descriptors")
            if row["original_label"] not in seen:
                bgr = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                for channel, cached in zip((2, 1), pair):
                    actual = surf.surf(np.ascontiguousarray(bgr[:, :, channel]), **preparation.SURF_OPTIONS).astype(np.float32)
                    if not np.array_equal(actual, cached):
                        raise ValueError("Fresh SURF extraction differs from saved descriptors")
                recomputed_descriptors += 1
                seen.add(row["original_label"])
            descriptors.append(pair)
    images = np.stack(images)
    if images.shape != (432, 64, 64, 2):
        raise ValueError("Unexpected CNN test tensor shape")
    truth = np.array([run.ALL_CLASSES.index(row["original_label"]) for row in selected], dtype=np.int64)
    eligible_indices = [run.ALL_CLASSES.index(label) for label in run.ELIGIBLE]
    with np.load(SOURCE / "cache/training_features.npz", allow_pickle=False) as archive:
        training_images = archive["images"]
    with np.load(SOURCE / "cache/training_bovw.npz", allow_pickle=False) as archive:
        training_bovw = archive["features"]
        training_ids = archive["sample_ids"].tolist()
    training_rows = sorted(run.read_csv(SOURCE / "manifests/train_noise_0.csv"), key=lambda row: row["sample_id"])
    if training_ids != [row["sample_id"] for row in training_rows]:
        raise ValueError("Training feature cache order changed")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    vocabulary = trained.io.joblib.load(SOURCE / "models/bovw_vocabulary.joblib")
    comparisons = []
    with threadpool_limits(limits=4):
        public_bovw = trained.encode_bovw(descriptors, vocabulary)
        for model_name, stem in (("BoVW + linear SVM", "bovw_linear_svm"), ("CNN", "cnn")):
            for level in run.LEVELS:
                if stem == "cnn":
                    checkpoint = torch.load(SOURCE / f"models/cnn_noise_{level}.pt", map_location="cpu", weights_only=True)
                    if checkpoint["classes"] != run.ALL_CLASSES:
                        raise ValueError("CNN class mapping changed")
                    model = trained.NoiseCNN(len(run.ALL_CLASSES))
                    model.load_state_dict(checkpoint["state_dict"])
                    actual = trained.predict_cnn(model, images)
                    local = trained.predict_cnn(model, training_images)
                else:
                    checkpoint = trained.io.joblib.load(SOURCE / f"models/{stem}_noise_{level}.joblib")
                    if checkpoint["classes"] != run.ALL_CLASSES or not np.array_equal(checkpoint["vocabulary"].cluster_centers_, vocabulary.cluster_centers_):
                        raise ValueError("SVM mapping or vocabulary changed")
                    actual = checkpoint["classifier"].predict(public_bovw)
                    local = checkpoint["classifier"].predict(training_bovw)
                actual_labels = [run.ALL_CLASSES[int(value)] for value in actual]
                recorded = run.read_csv(OUTPUT / f"predictions/{stem}_noise_{level}.csv")
                if [row["predicted_label"] for row in recorded] != actual_labels:
                    raise ValueError("Public predictions do not replay from the saved checkpoint")
                local_recorded = run.read_csv(SOURCE / f"training_predictions/{stem}_noise_{level}.csv")
                if ([row["sample_id"] for row in local_recorded] != training_ids or
                        [row["predicted_label"] for row in local_recorded] != [run.ALL_CLASSES[int(value)] for value in local]):
                    raise ValueError("Original training predictions do not replay from the saved checkpoint")
                accuracy = float(accuracy_score(truth, actual))
                macro_f1 = float(f1_score(truth, actual, labels=eligible_indices, average="macro", zero_division=0))
                recorded_metric = metrics[(model_name, level)]
                if abs(accuracy - float(recorded_metric["accuracy"])) > 1e-12 or abs(macro_f1 - float(recorded_metric["macro_f1"])) > 1e-12:
                    raise ValueError("Public metrics differ from replayed predictions")
                comparisons.append(dict(model=model_name, noise_level=level, accuracy=accuracy,
                                        public_predictions_reproduced=True, original_training_predictions_reproduced=True,
                                        most_common_predictions=dict(Counter(actual_labels).most_common(5))))
                print(f"REPLAY {model_name} {level}%: public and original training predictions match", flush=True)

    representation = dict(local_training=bbox_summary(training_images), public_pose_matched=bbox_summary(images),
                          note="The bounding box uses nonzero pixels of the 64x64 skeleton channel; differences describe input framing and do not prove a cause of errors.")
    run.write_json(OUTPUT / "diagnostics/representation.json", representation)
    verification = dict(status="passed", public_source_files_verified=len(selected), local_training_images_replayed=len(training_ids),
                        selection_reproduced_from_frozen_audit=True, feature_hashes_verified=len(selected),
                        fresh_surf_descriptor_pairs_verified=recomputed_descriptors, evaluated_model_replays=comparisons,
                        representation=representation)
    run.write_json(OUTPUT / "independent_verification.json", verification)
    print("Independent verification passed: six public and training checkpoint replays.", flush=True)


if __name__ == "__main__":
    main()
