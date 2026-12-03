"""Audit and evaluate frozen public inputs without fitting or changing models.

Run audit first and inspect its figures before prepare/evaluate. The existing
feature PNG cache is accepted only with matching recipe, source and PNG hashes.
The available SVMs are HOG models, not the missing BoVW models in the README.
"""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import random
import sqlite3

import cv2
import numpy as np

from . import feature_image_inputs as inputs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/feature_input_run"
DEFAULT_OUTPUT = ROOT / "results/public_evaluation_audit_3500"
PUBLIC_CLASSES = tuple("123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LEVELS = (0, 10, 20)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_once(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite different existing output: {path}")
        return
    with path.open("xb") as stream:
        stream.write(payload)


def write_json(path, value):
    write_once(path, (json.dumps(value, indent=2) + "\n").encode())


def write_csv(path, rows, fields=None):
    rows = list(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_once(path, stream.getvalue().encode())


def select_subset(rows, mapping, per_class=100, seed=42):
    """Stable, class-balanced sampling nested inside the existing frozen list."""
    if per_class < 1:
        raise ValueError("Images per class must be positive")
    if len({row["image_path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate public paths")
    if {row["original_label"] for row in rows} != set(PUBLIC_CLASSES):
        raise ValueError("Expected exactly the 35 public classes, excluding 0")
    for row in rows:
        if int(row["class_index"]) != mapping[row["original_label"]]:
            raise ValueError("Public class index differs from the training class name")
    generator = random.Random(seed)
    selected = []
    for label in PUBLIC_CLASSES:
        candidates = sorted((r for r in rows if r["original_label"] == label), key=lambda r: r["image_path"])
        if len(candidates) < per_class:
            raise ValueError(f"Too few public examples for {label}")
        selected.extend(generator.sample(candidates, per_class))
    return sorted(selected, key=lambda r: (r["original_label"], r["image_path"]))


def public_payload(row):
    path = (ROOT / row["image_path"]).resolve()
    if not path.is_relative_to((ROOT / "Download data").resolve()):
        raise ValueError("Public source must be inside Download data")
    if path.parent.name != row["original_label"]:
        raise ValueError("Public folder and actual class name differ")
    payload = path.read_bytes()
    if digest(payload) != row["file_sha256"]:
        raise ValueError(f"Original public image changed: {path}")
    return payload


def open_cache():
    connection = sqlite3.connect((SOURCE / "cache/public_feature_images.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    identity = json.loads(connection.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
    recipe, _ = inputs.recipe_signature()
    expected = dict(recipe=recipe, public_manifest=inputs.file_hash(SOURCE / "manifests/public_test_files.csv"))
    if identity != expected:
        connection.close()
        raise ValueError("Public feature cache has a different recipe or frozen source list")
    return connection


def cached_feature(connection, row):
    record = connection.execute("SELECT png, info FROM features WHERE path=?", (row["image_path"],)).fetchone()
    if record is None:
        raise ValueError(f"Public feature image is missing: {row['image_path']}")
    payload, metadata = record[0], json.loads(record[1])
    if metadata["source_file_sha256"] != row["file_sha256"] or digest(payload) != metadata["feature_png_sha256"]:
        raise ValueError("Cached feature/source checksum mismatch")
    if metadata["original_label"] != row["original_label"]:
        raise ValueError("Cached feature class name mismatch")
    array = inputs.feature_array(payload)  # Existing resize and explicit red/green channel order.
    return payload, metadata, array


def plotting(output):
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(output / "cache/matplotlib"))
    import matplotlib.pyplot as plt
    return plt


def model_inventory(mapping):
    import joblib
    import torch
    inventory = []
    for level in LEVELS:
        path = SOURCE / f"models/svm_noise_{level}.joblib"
        saved = joblib.load(path)
        pipeline = saved["pipeline"]
        if pipeline.n_features_in_ != 3528:
            raise ValueError("Unexpected SVM feature representation")
        inventory.append(dict(model="HOG + RBF SVM (not BoVW)", noise_level=level,
                              path=path.relative_to(ROOT).as_posix(), sha256=inputs.file_hash(path),
                              input="HOG separately on 64x64 SURF and skeleton channels; 3528 values; fitted scaler",
                              classes=pipeline.classes_.tolist()))
        path = SOURCE / f"models/cnn_noise_{level}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        classes = checkpoint["classes"]
        if {name: index for index, name in enumerate(classes)} != mapping:
            raise ValueError("CNN checkpoint class names differ from saved training mapping")
        if checkpoint["state_dict"]["features.0.weight"].shape[1] != 2 or checkpoint["input_channels"] != 2:
            raise ValueError("CNN checkpoint does not accept the expected two feature channels")
        inventory.append(dict(model="CNN", noise_level=level, path=path.relative_to(ROOT).as_posix(),
                              sha256=inputs.file_hash(path), input="64x64x2 uint8 red/green channels -> float32 NCHW / 255",
                              classes=classes, epochs_completed=checkpoint["epochs_completed"]))
    return inventory


def preview(output, selected):
    plt = plotting(output)
    catalog = read_csv(ROOT / "results/inspection/source_catalog.csv")
    examples = [next(row for row in selected if row["original_label"] == label) for label in ("A", "B", "C", "1", "5")]
    with open_cache() as connection:
        # Include a real detection failure as an additional example; never replace it.
        for row in selected:
            info = json.loads(connection.execute("SELECT info FROM features WHERE path=?", (row["image_path"],)).fetchone()[0])
            if info["hands"] == 0:
                if row not in examples:
                    examples.append(row)
                break
        inputs.initialize_worker()
        records = []
        figures = [plt.subplots(len(examples), 3, figsize=(10, 3 * len(examples)), squeeze=False) for _ in range(2)]
        for index, row in enumerate(examples):
            label = row["original_label"]
            training = next(r for r in catalog if r["original_label"] == label and r["existing_split"] == "train")
            feature_payload = (ROOT / training["feature_path"]).read_bytes()
            if digest(feature_payload) != training["feature_file_sha256"]:
                raise ValueError("Training feature image changed since inspection")
            original = cv2.imdecode(np.frombuffer(public_payload(row), np.uint8), cv2.IMREAD_COLOR)
            hands = inputs.PP.detect_hands(original, inputs.HANDS)
            rendered, gray, detected = inputs.render(original, hands)
            payload, metadata, array = cached_feature(connection, row)
            cached = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if not np.array_equal(rendered, cached):
                raise ValueError(f"Fresh preprocessing differs from the saved public feature pixels: {row['image_path']}")
            train_feature = cv2.imdecode(np.frombuffer(feature_payload, np.uint8), cv2.IMREAD_COLOR)
            train_gray = cv2.imread(str(ROOT / training["preprocessed_path"]), cv2.IMREAD_GRAYSCALE)
            if inputs.file_hash(ROOT / training["preprocessed_path"]) != training["preprocessed_file_sha256"]:
                raise ValueError("Training grayscale/landmark image changed")
            name = f"{index+1:02}_{label}_{Path(row['image_path']).stem}"
            write_once(output / f"previews/feature_images/{name}.png", payload)
            success, encoded = cv2.imencode(".png", gray)
            if not success:
                raise ValueError("Could not encode grayscale preview")
            write_once(output / f"previews/grayscale_landmarks/{name}.png", encoded.tobytes())
            for figure_index, (left, right) in enumerate(((train_feature, cached), (train_gray, gray))):
                _, axes = figures[figure_index]
                for column, picture in enumerate((left, original, right)):
                    axes[index, column].imshow(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB) if picture.ndim == 3 else picture,
                                               cmap="gray" if picture.ndim == 2 else None, vmin=0, vmax=255)
                    axes[index, column].set_axis_off()
                axes[index, 0].set_title(f"Class {label}: existing training image")
                axes[index, 1].set_title(f"Original public image: {label}")
                axes[index, 2].set_title(f"Same pipeline: {detected['hands']} hand(s)")
            records.append(dict(original_label=label, image_path=row["image_path"], training_image=training["feature_path"],
                                hands=detected["hands"], blank_skeleton=detected["blank_skeleton"],
                                fresh_pixels_match_cache=True, png_dimensions="256x256x3", blue_channel_zero=True,
                                cnn_dimensions="64x64x2", cnn_dtype="float32", normalized_min=float(array.min()/255),
                                normalized_max=float(array.max()/255), feature_png_sha256=metadata["feature_png_sha256"]))
        for (figure, _), name, title in zip(figures, ("feature_comparisons", "grayscale_landmark_comparisons"),
                ("Existing CNN representation: SURF red, skeleton green, blue zero",
                 "Grayscale + landmark stage documented for BoVW; fitted BoVW models unavailable")):
            figure.suptitle(title, fontsize=12)
            figure.tight_layout(rect=(0, 0, 1, .975))
            figure.savefig(output / f"previews/{name}.png", dpi=300)
            plt.close(figure)
    write_csv(output / "preview_audit.csv", records)
    return records


def audit(output):
    if output.exists():
        raise ValueError("Choose a fresh audit output directory; previous results are preserved")
    recipe, sources = inputs.recipe_signature()
    validation = json.loads((SOURCE / "feature_recipe_validation.json").read_text())
    config = json.loads((SOURCE / "experiment_config.json").read_text())
    if validation["status"] != "passed" or validation["recipe_sha256"] != recipe or config["feature_recipe_sha256"] != recipe:
        raise ValueError("Existing preprocessing validation is stale or failed")
    if inputs.file_hash(ROOT / "src/feature_image_experiment.py") != config["code_sha256"]:
        raise ValueError("CNN training/inference source differs from its saved configuration")
    if inputs.file_hash(ROOT / "src/label_noise_baselines.py") != config["shared_training_helpers_sha256"]:
        raise ValueError("Shared model source differs from the saved configuration")
    mapping_rows = read_csv(SOURCE / "class_mapping.csv")
    mapping = {r["class_name"]: int(r["class_index"]) for r in mapping_rows}
    selected = select_subset(read_csv(SOURCE / "manifests/public_test_files.csv"), mapping)
    actual_counts = {p.name: sum(f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} for f in p.iterdir())
                     for p in (ROOT / "Download data").iterdir() if p.is_dir()}
    if actual_counts != {label: 1200 for label in PUBLIC_CLASSES}:
        raise ValueError(f"Public folder does not match the expected 35 x 1200 images: {actual_counts}")
    inventory = model_inventory(mapping)
    output.mkdir(parents=True)
    write_csv(output / "public_test_files.csv", selected)
    write_csv(output / "class_mapping.csv", [dict(class_name=name, training_index=index, public_test_images=100 if name in PUBLIC_CLASSES else 0)
                                           for name, index in mapping.items()])
    write_json(output / "model_inventory.json", inventory)
    run = dict(seed=42, images_per_class=100, public_test_images=3500,
               selection="100 per class sampled from the existing frozen 10000-image manifest",
               source_manifest_sha256=inputs.file_hash(SOURCE / "manifests/public_test_files.csv"),
               selected_manifest_sha256=inputs.file_hash(output / "public_test_files.csv"),
               recipe_sha256=recipe, source_code_sha256=sources, audit_script_sha256=inputs.file_hash(Path(__file__)),
               public_label_noise=False, retraining=False, models=inventory,
               bovw_status="unavailable: no fitted vocabulary or BoVW classifiers in this checkout or nearby projects",
               internal_test_status="unavailable for these checkpoints: all 2160 self-collected files were used for training",
               preprocessing_mismatch=False,
               preprocessing_finding="The latest feature-input evaluation already uses the validated training representation. No new transform or parameter tuning is warranted.")
    write_json(output / "audit.json", run)
    records = preview(output, selected)
    report = ("PUBLIC EVALUATION PREPROCESSING AUDIT\n\n"
              "The latest evaluation already converts public RGB photographs into the same validated training feature representation.\n"
              "Pipeline: existing MediaPipe detection -> existing safe crop (two hands required; padding 0.80) -> grayscale -> "
              "CLAHE (2.0, 8x8) -> Gaussian 3x3 -> median 3 -> 256x256 letterbox -> existing landmark overlay -> "
              "existing SURF keypoint heat map and separate skeleton -> red/green composite, zero blue.\n"
              "CNN: existing 64x64x2 channels, float32 NCHW divided by 255. Stored composites are never sent through raw-photo preprocessing again.\n"
              "The README describes another 100x100 CNN and Mahotas SURF/BoVW experiment whose model artifacts are absent. "
              "Its SVM requires the grayscale/landmark image and a fitted vocabulary, not the red/green PNG.\n"
              "Available SVM files are HOG+RBF SVM (3528 dimensions); they cannot be reported as BoVW.\n"
              "3500-image manifest: seed 42, exactly 100 per public class, nested in the existing frozen public subset.\n"
              "Class names preserve all 36 training indices; public truth has 35 classes; any prediction of 0 remains an error.\n"
              f"Preview examples: {len(records)}; fresh pixels match the cached pipeline; detection failures are included.\n"
              "No model has been retrained and no original public image modified.\n"
              "Inspect previews/feature_comparisons.png and previews/grayscale_landmark_comparisons.png before prepare/evaluate.\n")
    write_once(output / "audit_summary.txt", report.encode())
    print(report, flush=True)


def checked_run(output):
    run = json.loads((output / "audit.json").read_text())
    recipe, _ = inputs.recipe_signature()
    if run["recipe_sha256"] != recipe or run["audit_script_sha256"] != inputs.file_hash(Path(__file__)):
        raise ValueError("Audit code or preprocessing changed; create a fresh audit")
    if run["selected_manifest_sha256"] != inputs.file_hash(output / "public_test_files.csv"):
        raise ValueError("Frozen public subset changed")
    for model in run["models"]:
        if inputs.file_hash(ROOT / model["path"]) != model["sha256"]:
            raise ValueError("An existing trained model changed")
    if not (output / "previews/feature_comparisons.png").is_file():
        raise ValueError("Generate and inspect sample comparisons first")
    return run, read_csv(output / "public_test_files.csv")


def prepare(output):
    run, rows = checked_run(output)
    arrays, audit_rows = [], []
    with open_cache() as connection:
        for index, row in enumerate(rows, 1):
            public_payload(row)  # Rehash every selected original, without altering it.
            payload, metadata, array = cached_feature(connection, row)
            target = Path("processed_public") / row["original_label"] / (Path(row["image_path"]).name + ".png")
            write_once(output / target, payload)
            arrays.append(array)
            audit_rows.append(dict(image_path=row["image_path"], original_label=row["original_label"],
                                   processed_path=target.as_posix(), source_file_sha256=row["file_sha256"],
                                   feature_png_sha256=digest(payload), hands=metadata["hands"],
                                   blank_skeleton=metadata["blank_skeleton"], blank_heatmap=metadata["blank_heatmap"],
                                   crop_method=metadata["crop_method"], reused_verified_cache=True))
            if index % 500 == 0:
                print(f"Verified and exported {index}/3500 public feature PNGs", flush=True)
    arrays = np.stack(arrays)
    path = output / "cnn_inputs.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["images"], arrays):
                raise ValueError("Existing CNN input arrays differ")
    else:
        payload = BytesIO()
        np.savez_compressed(payload, images=arrays, labels=np.array([r["original_label"] for r in rows]))
        write_once(path, payload.getvalue())
    write_csv(output / "preprocessing_audit.csv", audit_rows)
    failures = [row for row in audit_rows if row["hands"] == 0]
    write_csv(output / "landmark_detection_failures.csv", failures, list(audit_rows[0]))
    summary = dict(images=len(rows), hard_processing_errors=0, landmark_detection_failures=len(failures),
                   landmark_failure_rate=len(failures)/len(rows), blank_heatmaps=sum(r["blank_heatmap"] for r in audit_rows),
                   failed_detections_retained=True, excluded_images=0, arrays_shape=list(arrays.shape),
                   normalization="Existing CNN float32 NCHW /255 at inference", public_label_noise=False,
                   recipe_sha256=run["recipe_sha256"])
    write_json(output / "preprocessing_summary.json", summary)
    print(json.dumps(summary), flush=True)


def classification_metrics(truth, predicted, public_classes=PUBLIC_CLASSES):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, labels=list(public_classes),
                                                            average="macro", zero_division=0)
    return dict(accuracy=float(accuracy_score(truth, predicted)), macro_precision=float(precision),
                macro_recall=float(recall), macro_f1=float(f1))


def evaluate(output):
    run, rows = checked_run(output)
    if (output / "metrics.csv").exists():
        raise ValueError("Evaluation already exists; previous results will not be overwritten")
    plt = plotting(output)
    import torch
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    from .feature_image_experiment import FeatureCNN, predict_cnn
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    with np.load(output / "cnn_inputs.npz", allow_pickle=False) as saved:
        images, truth = saved["images"], saved["labels"]
    if images.shape != (3500, 64, 64, 2) or list(truth) != [r["original_label"] for r in rows]:
        raise ValueError("Prepared arrays do not match the frozen test subset")
    preprocessing = json.loads((output / "preprocessing_summary.json").read_text())
    results, comparison, checks = [], [], []
    for level in LEVELS:
        model_record = next(m for m in run["models"] if m["model"] == "CNN" and m["noise_level"] == level)
        saved = torch.load(ROOT / model_record["path"], map_location="cpu", weights_only=False)
        classes = saved["classes"]
        model = FeatureCNN(len(classes))  # Reuse existing architecture; load existing weights only.
        model.load_state_dict(saved["state_dict"], strict=True)
        predicted = np.array(classes)[predict_cnn(model, images)]
        metrics = classification_metrics(truth, predicted)
        result = dict(model="CNN", noise_level=level, public_test_images=len(rows), **metrics,
                      predicted_zero=int((predicted == "0").sum()), preprocessing_failure_rate=preprocessing["landmark_failure_rate"])
        results.append(result)
        write_csv(output / f"predictions/cnn_noise_{level}.csv",
                  [dict(image_path=row["image_path"], true_class=str(t), predicted_class=str(p), correct=int(t==p))
                   for row,t,p in zip(rows,truth,predicted)])
        matrix = confusion_matrix(truth, predicted, labels=classes)
        write_csv(output / f"confusion_matrices/cnn_noise_{level}.csv",
                  [dict(true_class=name, **{label:int(value) for label,value in zip(classes, matrix[index])})
                   for index,name in enumerate(classes)])
        precision, recall, f1, support = precision_recall_fscore_support(truth,predicted,labels=classes,zero_division=0)
        write_csv(output / f"per_class/cnn_noise_{level}.csv",
                  [dict(class_name=name, test_images=int(support[i]), correct=int(matrix[i,i]), precision=float(precision[i]),
                        recall=float(recall[i]), f1=float(f1[i])) for i,name in enumerate(classes)])
        figure, axes = plt.subplots(figsize=(12,10))
        shown = axes.imshow(matrix, cmap="Blues")
        figure.colorbar(shown, ax=axes)
        axes.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
                 xlabel="Predicted class", ylabel="Actual class", title=f"CNN {level}% training noise: same 3500 public images")
        figure.tight_layout()
        (output / "graphs").mkdir(exist_ok=True)
        figure.savefig(output / f"graphs/confusion_cnn_noise_{level}.png", dpi=300)
        plt.close(figure)
        old_rows = {r["image_path"]:r for r in read_csv(SOURCE / f"predictions/cnn_noise_{level}.csv")}
        old_evidence = json.loads((SOURCE / f"predictions/cnn_noise_{level}_evidence.json").read_text())
        if old_evidence["model_sha256"] != model_record["sha256"]:
            raise ValueError("Earlier predictions belong to different model weights; comparison prohibited")
        previous = np.array([old_rows[r["image_path"]]["predicted_label"] for r in rows])
        if any(old_rows[r["image_path"]]["original_label"] != r["original_label"] for r in rows):
            raise ValueError("Earlier prediction class names do not match the subset")
        if not np.array_equal(previous,predicted):
            raise ValueError("Reused preprocessing did not reproduce the existing saved-model predictions")
        comparison.append(dict(model="CNN", noise_level=level, public_test_images=len(rows),
                               previous_accuracy=classification_metrics(truth,previous)["accuracy"],
                               current_accuracy=metrics["accuracy"], same_images=True, same_weights=True,
                               identical_predictions=True, preprocessing_changed=False))
        checks.append(dict(noise_level=level, checkpoint_sha256_unchanged=inputs.file_hash(ROOT/model_record["path"])==model_record["sha256"],
                           predictions_reproduced_for_all_3500_images=True, digit_zero_retained_as_error=True))
        print(f"CNN {level}%: accuracy={metrics['accuracy']:.2%}, macro F1={metrics['macro_f1']:.4f}",flush=True)
    write_csv(output / "metrics.csv",results)
    write_csv(output / "previous_same_images_comparison.csv",comparison)
    figure, axes = plt.subplots(figsize=(8,5))
    axes.plot(LEVELS,[100*r["accuracy"] for r in results],marker="o",label="Existing CNN checkpoints")
    for level,row in zip(LEVELS,results):
        axes.annotate(f"{100*row['accuracy']:.2f}%",(level,100*row["accuracy"]),xytext=(0,9),textcoords="offset points",ha="center")
    axes.set(xlabel="Training label noise (%)",ylabel="Public test accuracy (%)",xticks=LEVELS,ylim=(0,100),
             title="Fixed 3500-image public test set; verified existing preprocessing")
    axes.legend()
    axes.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output/"graphs/accuracy_vs_label_noise.png",dpi=300)
    plt.close(figure)
    figure, axes = plt.subplots(figsize=(8,5))
    x=np.arange(3)
    axes.bar(x-.18,[100*r["previous_accuracy"] for r in comparison],.36,label="Previous predictions on these same images")
    axes.bar(x+.18,[100*r["current_accuracy"] for r in comparison],.36,label="Re-inference with verified existing preprocessing")
    axes.set(xticks=x,xticklabels=[f"{level}%" for level in LEVELS],xlabel="Training label noise",ylabel="Accuracy (%)",ylim=(0,100),
             title="Same CNN weights and test images; preprocessing was already applied")
    axes.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output/"graphs/previous_vs_verified_preprocessing.png",dpi=300)
    plt.close(figure)
    write_json(output/"verification.json",dict(status="passed",public_test_images=3500,classes=35,checks=checks,
                public_training=False,public_label_noise=False,excluded_images=0,bovw_evaluation="not performed: fitted artifacts unavailable"))
    limitations=dict(bovw=run["bovw_status"],internal_test=run["internal_test_status"],
                     comparisons_not_generated=["BoVW versus CNN: BoVW models/vocabulary unavailable",
                                                "Internal versus external test: these checkpoints have no held-out internal test"],
                     causal_preprocessing_improvement="None claimed: previous and current predictions agree on identical images and weights")
    write_json(output/"limitations.json",limitations)
    summary="EVALUATION COMPLETE FOR THE THREE AVAILABLE CNN CHECKPOINTS\n\n"
    summary += "\n".join(f"CNN {r['noise_level']}%: accuracy {r['accuracy']:.2%}; macro precision {r['macro_precision']:.4f}; macro recall {r['macro_recall']:.4f}; macro F1 {r['macro_f1']:.4f}" for r in results)
    summary += f"\n\nLandmark detection failures retained: {preprocessing['landmark_detection_failures']}/3500 ({preprocessing['landmark_failure_rate']:.2%}).\n"
    summary += "The earlier preprocessing already matched. All 3500 predictions per checkpoint reproduce the prior saved predictions.\n"
    summary += "BoVW evaluation and valid internal-test comparison remain unavailable; see limitations.json. HOG classifiers are not substituted.\n"
    write_once(output/"evaluation_summary.txt",summary.encode())
    print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("audit","prepare","evaluate"),required=True)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to((ROOT/"results").resolve()) or output==(ROOT/"results").resolve() or output.is_relative_to(SOURCE.resolve()):
        parser.error("Use a separate new audit folder under results")
    cv2.setNumThreads(1)
    if args.phase=="audit": audit(output)
    elif args.phase=="prepare": prepare(output)
    else: evaluate(output)


if __name__=="__main__":
    main()
