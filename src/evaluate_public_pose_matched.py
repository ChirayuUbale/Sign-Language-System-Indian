"""Evaluate the six saved label-noise models on a pose-matched public subset.

Selection is frozen before prediction and uses same-label hand landmarks only.
It allows left/right reflection and modest rotation. Accuracy describes this
selected subset, not a random or representative sample of the public dataset.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path, PureWindowsPath
import random
import time

import cv2
import numpy as np

from . import feature_image_inputs as recipe
from . import pose_similarity
from . import prepare_public_test_sample as preparation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bovw_linear_cnn_training"
DEFAULT_OUTPUT = ROOT / "results/public_pose_matched_432"
EXCLUDED = tuple("0789EF")
ELIGIBLE = tuple("123456ABCDGHIJKLMNOPQRSTUVWXYZ")
LEVELS = (0, 10, 20)
ALL_CLASSES = sorted("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_WORKER_REFERENCES = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def configuration(seed, candidates_per_class, max_degrees):
    signature, recipe_sources = recipe.recipe_signature()
    validation = json.loads((ROOT / "results/feature_input_run/feature_recipe_validation.json").read_text(encoding="utf-8"))
    if validation["status"] != "passed" or validation["recipe_sha256"] != signature:
        raise ValueError("Training feature recipe validation is missing or stale")
    names = [f"models/bovw_linear_svm_noise_{level}.joblib" for level in LEVELS]
    names += [f"models/cnn_noise_{level}.pt" for level in LEVELS]
    names += ["models/bovw_vocabulary.joblib"]
    source_hashes = {name: sha256(SOURCE / name) for name in names}
    inputs = (ROOT / "Preprocessed_Data_Final/mediapipe_landmarks.csv",
              SOURCE / "manifests/train_noise_0.csv",
              ROOT / "results/inspection/public_image_inventory.csv")
    if len(ELIGIBLE) != 30 or set(ELIGIBLE) & set(EXCLUDED):
        raise ValueError("Incorrect public sign selection")
    return dict(seed=seed, test_images=432, candidates_per_class=candidates_per_class,
                eligible_labels=list(ELIGIBLE), excluded_labels=list(EXCLUDED),
                max_rotation_degrees=max_degrees, reflection_allowed=True,
                same_test_set_for_all_models=True, test_labels="clean",
                selection="same-label landmark distance; full-hand-count matches before partial; no model predictions",
                source_hashes=source_hashes,
                input_hashes={p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs},
                feature_recipe_sha256=signature, recipe_source_hashes=recipe_sources,
                code_hashes={p.relative_to(ROOT).as_posix(): sha256(p) for p in
                             (Path(__file__).resolve(), ROOT / "src/pose_similarity.py")})


def collected_references():
    manifest = read_csv(SOURCE / "manifests/train_noise_0.csv")
    if len(manifest) != 2160 or set(Counter(r["original_label"] for r in manifest).values()) != {60}:
        raise ValueError("Expected 2,160 original training samples, 60 per sign")
    landmark_path = ROOT / "Preprocessed_Data_Final/mediapipe_landmarks.csv"
    landmarks = {}
    for row in read_csv(landmark_path):
        sample_id = PureWindowsPath(row["image"]).with_suffix(".png").as_posix()
        if sample_id in landmarks:
            raise ValueError("Duplicate landmark sample identity")
        landmarks[sample_id] = json.loads(row["landmarks_json"])
    refs, seen = [], set()
    for row in manifest:
        label, sample_id = row["original_label"], row["sample_id"]
        if label not in ELIGIBLE:
            continue
        if sample_id not in landmarks:
            raise ValueError(f"Missing training landmarks: {sample_id}")
        group = (label, row["group_sha256"])
        if group in seen:
            continue
        seen.add(group)
        refs.append(dict(label=label, sample_id=sample_id, hands=landmarks[sample_id]))
    packed = pose_similarity.pack_references(refs)
    if set(packed) != set(ELIGIBLE):
        raise ValueError("An eligible sign has no valid collected reference landmarks")
    return packed, refs


def choose_candidate_pool(seed, candidates_per_class):
    inventory = read_csv(ROOT / "results/inspection/public_image_inventory.csv")
    by_label = defaultdict(list)
    for row in inventory:
        label = row["class"]
        if label in ELIGIBLE and not row.get("error"):
            path = PureWindowsPath(row["path"]).as_posix()
            if Path(path).parent.name != label:
                raise ValueError("Downloaded folder does not match its label")
            by_label[label].append(row)
    rng = random.Random(seed)
    candidates = []
    for label in ELIGIBLE:
        available = sorted(by_label[label], key=lambda row: row["path"])
        if len(available) < candidates_per_class:
            raise ValueError(f"Insufficient downloaded candidates for {label}")
        for row in rng.sample(available, candidates_per_class):
            candidates.append(dict(image_path=row["path"], original_label=label,
                                   class_index=ALL_CLASSES.index(label), file_sha256=row["file_sha256"]))
    return sorted(candidates, key=lambda row: (row["original_label"], row["image_path"]))


def initialize_matching_worker(references):
    global _WORKER_REFERENCES
    _WORKER_REFERENCES = references
    recipe.initialize_worker()


def score_candidate(task):
    row, max_degrees = task
    path = (ROOT / row["image_path"]).resolve()
    if not path.is_relative_to((ROOT / "Download data").resolve()) or path.parent.name != row["original_label"]:
        raise ValueError("Candidate is outside its public class folder")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Downloaded source changed: {path}")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode candidate {path}")
    hands = recipe.PP.detect_hands(image, recipe.HANDS)
    match = pose_similarity.match_pose(hands, row["original_label"], _WORKER_REFERENCES, max_degrees)
    return dict(row, detected_hands=len(hands), match_type=match["match_type"] if match else "unmatched",
                distance=match["distance"] if match else "", reference_id=match["reference_id"] if match else "",
                reflected=match["reflected"] if match else "",
                rotation_degrees=match["rotation_degrees"] if match else "",
                swapped_hands=match["swapped_hands"] if match else "")


def select_samples(output, config, workers):
    audit_path = output / "selection/candidate_audit.csv"
    selected_path = output / "selection/test_manifest.csv"
    if selected_path.exists() and (output / "metrics.csv").exists():
        return read_csv(selected_path)
    pool = choose_candidate_pool(config["seed"], config["candidates_per_class"])
    pool_path = output / "selection/candidate_pool.csv"
    if pool_path.exists():
        expected = [{k: str(v) for k, v in row.items()} for row in pool]
        if read_csv(pool_path) != expected:
            raise ValueError("Candidate pool changed")
    else:
        write_csv(pool_path, pool)
    refs, ref_rows = collected_references()
    if audit_path.exists():
        scored = read_csv(audit_path)
        if len(scored) != len(pool) or {row["image_path"] for row in scored} != {row["image_path"] for row in pool}:
            raise ValueError("Candidate similarity audit is incomplete")
    else:
        started = time.perf_counter()
        context = multiprocessing.get_context("spawn")
        scored = []
        print(f"MATCHING: {len(pool)} randomly chosen candidates; {config['candidates_per_class']} per sign; "
              f"mirror and +/-{config['max_rotation_degrees']} degrees allowed", flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                 initializer=initialize_matching_worker, initargs=(refs,)) as executor:
            tasks = ((row, config["max_rotation_degrees"]) for row in pool)
            for count, item in enumerate(executor.map(score_candidate, tasks, chunksize=8), 1):
                scored.append(item)
                if count % 300 == 0:
                    print(f"  matched {count}/{len(pool)} candidates ({time.perf_counter()-started:.0f}s)", flush=True)
        write_csv(audit_path, scored)
    quotas = pose_similarity.balanced_quotas(ELIGIBLE, config["test_images"], config["seed"])
    picked = pose_similarity.choose_matches(scored, quotas)
    counts = Counter()
    chosen = []
    for row in picked:
        label = row["original_label"]
        counts[label] += 1
        chosen.append(dict(sample_id=f"public/{label}/{Path(row['image_path']).name}",
                           image_path=row["image_path"], original_label=label, assigned_label=label,
                           is_noisy=False, class_index=ALL_CLASSES.index(label), sample_rank=counts[label],
                           file_sha256=row["file_sha256"], detected_hands=row["detected_hands"],
                           match_type=row["match_type"], distance=row["distance"], reference_id=row["reference_id"],
                           reflected=row["reflected"], rotation_degrees=row["rotation_degrees"],
                           swapped_hands=row["swapped_hands"]))
    if len(chosen) != 432 or dict(counts) != quotas or len({row["image_path"] for row in chosen}) != 432:
        raise ValueError("Incorrect frozen test selection")
    if selected_path.exists():
        if read_csv(selected_path) != [{k: str(v) for k, v in row.items()} for row in chosen]:
            raise ValueError("Existing frozen test selection differs")
    else:
        write_csv(selected_path, chosen)
    summary = dict(candidate_images=len(pool), eligible_signs=len(ELIGIBLE), test_images=len(chosen),
                   test_counts=dict(counts), candidate_match_types=dict(Counter(row["match_type"] for row in scored)),
                   selected_match_types=dict(Counter(row["match_type"] for row in chosen)),
                   collected_reference_groups=len(ref_rows), used_model_predictions=False,
                   selection_manifest_sha256=sha256(selected_path))
    write_json(output / "selection/summary.json", summary)
    print("FROZEN SELECTION: " + json.dumps(summary), flush=True)
    return read_csv(selected_path)


def prepare_features(output, selected, workers):
    path = output / "preparation/processed_public_test.csv"
    if path.exists():
        records = read_csv(path)
        if [r["image_path"] for r in records] != [r["image_path"] for r in selected]:
            raise ValueError("Prepared sample identities differ from the frozen selection")
        return records
    print(f"PREPARING: same saved feature recipe for {len(selected)} public images", flush=True)
    context = multiprocessing.get_context("spawn")
    records = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=preparation.initialize_worker) as executor:
        tasks = ((row, str(output / "preparation")) for row in selected)
        for count, record in enumerate(executor.map(preparation.process_selected, tasks, chunksize=4), 1):
            records.append(record)
            if count % 54 == 0:
                print(f"  processed {count}/{len(selected)}", flush=True)
    write_csv(path, records)
    print(f"PREPARED: {len(records)} images, {sum(bool(r['blank_skeleton']) for r in records)} blank skeletons retained", flush=True)
    return read_csv(path)


def evaluate(output, config, records):
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from threadpoolctl import threadpool_limits
    from . import train_label_noise_models as trained

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    if len(records) != 432:
        raise ValueError("Expected 432 frozen test records")
    images, descriptors = [], []
    for row in records:
        if row["original_label"] not in ELIGIBLE or row["assigned_label"] != row["original_label"]:
            raise ValueError("Excluded sign or corrupted test label")
        if sha256(ROOT / row["image_path"]) != row["file_sha256"]:
            raise ValueError("Original downloaded test image changed")
        png = ROOT / row["feature_image_path"]
        if sha256(png) != row["feature_png_sha256"]:
            raise ValueError("Prepared feature image changed")
        images.append(recipe.feature_array(png.read_bytes()))
        with np.load(ROOT / row["descriptor_path"], allow_pickle=False) as saved:
            pair = (saved["heatmap"], saved["skeleton"])
            if any(p.ndim != 2 or p.shape[1] != 64 or not np.isfinite(p).all() for p in pair):
                raise ValueError("Invalid SURF descriptor dimensions")
            descriptors.append(pair)
    images = np.stack(images)
    if images.shape != (432, 64, 64, 2):
        raise ValueError("Incorrect CNN input shape")
    y = np.array([ALL_CLASSES.index(row["original_label"]) for row in records], dtype=np.int64)
    labels = np.arange(len(ALL_CLASSES))
    evaluated_indices = [ALL_CLASSES.index(label) for label in ELIGIBLE]
    vocabulary = trained.io.joblib.load(SOURCE / "models/bovw_vocabulary.joblib")
    with threadpool_limits(limits=4):
        features = trained.encode_bovw(descriptors, vocabulary)
        results = []
        for name, stem in (("BoVW + linear SVM", "bovw_linear_svm"), ("CNN", "cnn")):
            for level in LEVELS:
                model_path = SOURCE / f"models/{stem}_noise_{level}.{'pt' if stem == 'cnn' else 'joblib'}"
                if sha256(model_path) != config["source_hashes"][f"models/{model_path.name}"]:
                    raise ValueError("Saved model checkpoint changed")
                if stem == "cnn":
                    saved = torch.load(model_path, map_location="cpu", weights_only=True)
                    if saved["classes"] != ALL_CLASSES:
                        raise ValueError("CNN class mapping differs")
                    model = trained.NoiseCNN(len(ALL_CLASSES))
                    model.load_state_dict(saved["state_dict"])
                    predicted = trained.predict_cnn(model, images)
                else:
                    saved = trained.io.joblib.load(model_path)
                    if saved["classes"] != ALL_CLASSES or not np.array_equal(saved["vocabulary"].cluster_centers_, vocabulary.cluster_centers_):
                        raise ValueError("SVM class mapping or vocabulary differs")
                    predicted = saved["classifier"].predict(features)
                matrix = confusion_matrix(y, predicted, labels=labels)
                predictions = [dict(image_path=row["image_path"], true_label=row["original_label"],
                                    predicted_label=ALL_CLASSES[int(p)], correct=int(int(p) == int(t)),
                                    match_type=row["match_type"], distance=row["distance"], reference_id=row["reference_id"])
                               for row, t, p in zip(records, y, predicted)]
                write_csv(output / f"predictions/{stem}_noise_{level}.csv", predictions)
                per_class = [dict(sign=label, test_images=int(matrix[index].sum()), correct=int(matrix[index, index]),
                                  accuracy=float(matrix[index, index] / matrix[index].sum()))
                             for label, index in zip(ELIGIBLE, evaluated_indices)]
                write_csv(output / f"per_class/{stem}_noise_{level}.csv", per_class)
                matrix_path = output / f"confusion_matrices/{stem}_noise_{level}.npz"
                matrix_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(matrix_path, matrix=matrix, classes=np.array(ALL_CLASSES))
                result = dict(model=name, noise_level=level, test_images=len(records),
                              correct=int(np.count_nonzero(y == predicted)), accuracy=float(accuracy_score(y, predicted)),
                              macro_f1=float(f1_score(y, predicted, labels=evaluated_indices, average="macro", zero_division=0)),
                              excluded_label_predictions=int(sum(ALL_CLASSES[int(p)] in EXCLUDED for p in predicted)))
                results.append(result)
                write_csv(output / "metrics.csv", results)
                print(f"PUBLIC {name} {level}%: {result['correct']}/{len(records)} ({result['accuracy']:.2%})", flush=True)
    return results


def verify(output, config, selected, records, results):
    if len(selected) != 432 or len(records) != 432 or len(results) != 6:
        raise ValueError("Incomplete selection or evaluation")
    selected_paths = [row["image_path"] for row in selected]
    if selected_paths != [row["image_path"] for row in records] or len(set(selected_paths)) != 432:
        raise ValueError("Prepared inputs differ from the frozen selection")
    counts = Counter(row["original_label"] for row in selected)
    expected = pose_similarity.balanced_quotas(ELIGIBLE, 432, config["seed"])
    if dict(counts) != expected or any(row["original_label"] in EXCLUDED for row in selected):
        raise ValueError("Excluded signs or wrong per-sign counts")
    truth = {row["image_path"]: row["original_label"] for row in selected}
    for result in results:
        stem = "cnn" if result["model"] == "CNN" else "bovw_linear_svm"
        predictions = read_csv(output / f"predictions/{stem}_noise_{result['noise_level']}.csv")
        if len(predictions) != 432 or {p["image_path"] for p in predictions} != set(truth):
            raise ValueError("Missing or duplicate predictions")
        correct = sum(truth[p["image_path"]] == p["predicted_label"] for p in predictions)
        if correct != result["correct"] or any(p["true_label"] != truth[p["image_path"]] or
                                               int(p["correct"]) != int(p["true_label"] == p["predicted_label"])
                                               for p in predictions):
            raise ValueError("Saved prediction/accuracy mismatch")
        matrix = np.load(output / f"confusion_matrices/{stem}_noise_{result['noise_level']}.npz", allow_pickle=False)["matrix"]
        if matrix.shape != (36, 36) or int(matrix.sum()) != 432 or int(np.trace(matrix)) != correct:
            raise ValueError("Confusion matrix is inconsistent")
    for name, digest in config["source_hashes"].items():
        if sha256(SOURCE / name) != digest:
            raise ValueError("Original checkpoint or vocabulary changed")
    report = dict(status="passed", frozen_test_images=432, evaluated_signs=len(ELIGIBLE),
                  excluded_labels=list(EXCLUDED), test_labels_clean=True, six_models_same_test_images=True,
                  model_and_vocabulary_hashes_unchanged=True, all_predictions_and_metrics_recomputed=True,
                  selection_used_model_predictions=False, selection_manifest_sha256=sha256(output / "selection/test_manifest.csv"),
                  selected_match_types=dict(Counter(row["match_type"] for row in selected)))
    write_json(output / "verification.json", report)
    return report


def write_report(output, config, results, verification):
    counts = Counter(row["match_type"] for row in read_csv(output / "selection/test_manifest.csv"))
    table = "\n".join(f"| {r['model']} | {r['noise_level']}% | {r['correct']}/{r['test_images']} | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} |" for r in results)
    text = f'''# Pose-matched public evaluation

The six original saved models were each trained on 2,160 local images. This run
evaluates all six on the same 432 downloaded public images, with 14 or 15 images
for each of 30 included signs. 0, 7, 8, 9, E and F are excluded from the test
images. Test labels remain clean; models still output all 36 classes and a
prediction of an excluded sign counts as an error.

The sample was selected from {config['candidates_per_class']} random candidates
per included sign using 2D hand-landmark similarity to same-label local training
examples. The comparison allows reflection and rotations up to +/-
{config['max_rotation_degrees']} degrees, as well as swapping hand order. Full
detected-hand-count matches are preferred; {counts.get('partial', 0)} selected
images use a weaker single-hand match when counts do not match. Neither model
predictions nor accuracy were used to select images. The images were not flipped
or rotated for inference; these transforms were allowed for selection only.

These are **pose-matched subset accuracies**, not an unbiased estimate of accuracy
across the complete downloaded dataset. The landmark distance is a visual
heuristic and does not prove two photos show the same sign; nearby frames or
augmentations may also be similar. Public images have been used for earlier
exploratory evaluations of other models in this project.

Each selected public image was run through the same existing crop, preprocessing,
SURF-heatmap and skeleton recipe used for training. The CNN uses the two resized
feature channels; the SVM uses SURF descriptors and the saved training-only BoVW
vocabulary. No models or vocabulary were fitted on public images.

| Model | Training label noise | Correct | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
{table}

`selection/candidate_pool.csv` records the candidate draw,
`selection/candidate_audit.csv` the pose comparisons, and
`selection/test_manifest.csv` the frozen test set. `preparation/` holds the
generated features. Per-image predictions, per-sign results, 36-class confusion
matrices, `metrics.csv`, and `verification.json` are saved alongside this file.
Verification: {verification['status']}.
'''
    (output / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates-per-class", type=int, default=100)
    parser.add_argument("--max-degrees", type=float, default=20.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()) or output in ((ROOT / "results").resolve(), SOURCE.resolve()):
        parser.error("Use a separate output folder under results")
    if args.workers < 1 or args.candidates_per_class < 15 or not 0 <= args.max_degrees <= 180:
        parser.error("Invalid worker, candidate, or rotation setting")
    config = configuration(args.seed, args.candidates_per_class, args.max_degrees)
    config_path = output / "configuration.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text(encoding="utf-8")) != config:
            parser.error("Existing run requires --resume and identical inputs and settings")
    else:
        write_json(config_path, config)
    write_json(output / "run_status.json", dict(status="running", phase="selection"))
    selected = select_samples(output, config, args.workers)
    write_json(output / "run_status.json", dict(status="running", phase="preparation"))
    records = prepare_features(output, selected, args.workers)
    write_json(output / "run_status.json", dict(status="running", phase="evaluation"))
    results = evaluate(output, config, records)
    verification = verify(output, config, selected, records, results)
    write_report(output, config, results, verification)
    write_json(output / "run_status.json", dict(status="complete", test_images=432, models=6, verification="passed"))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
