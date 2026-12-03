"""Freeze and preview 12 public test images per sign, without training a model.

Run from the repository root: python -B -u -m src.prepare_public_test_sample
The sample is drawn from the full public inventory, independently of detections.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np

from . import feature_image_inputs as recipe


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/public_test_12_per_sign"
SURF_OPTIONS = dict(nr_octaves=4, nr_scales=6, initial_step_size=1,
                    threshold=0.1, max_points=128, descriptor_only=True)
LOCAL_SURF = None


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def choose_public_sample(inventory, classes, per_class=12, seed=42):
    """Uniform sampling without replacement within each supported class."""
    if per_class < 1:
        raise ValueError("At least one public test image per sign is required")
    valid = [r for r in inventory if not r.get("error") and r["class"] in classes]
    if len({r["path"] for r in valid}) != len(valid):
        raise ValueError("Public inventory contains duplicate paths")
    by_class = defaultdict(list)
    for row in valid:
        by_class[row["class"]].append(row)
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(by_class):
        candidates = sorted(by_class[label], key=lambda r: r["path"])
        if len(candidates) < per_class:
            raise ValueError(f"Insufficient public images for sign {label}")
        indices = rng.choice(len(candidates), size=per_class, replace=False)
        chosen = sorted((candidates[int(i)] for i in indices), key=lambda r: r["path"])
        for rank, row in enumerate(chosen, 1):
            selected.append(dict(sample_id=f"public/{label}/{Path(row['path']).name}",
                                 image_path=row["path"], original_label=label,
                                 assigned_label=label, is_noisy=False,
                                 class_index=classes.index(label), sample_rank=rank,
                                 file_sha256=row["file_sha256"]))
    return selected


def initialize_worker():
    global LOCAL_SURF
    recipe.initialize_worker()
    try:
        from mahotas.features import surf
    except ModuleNotFoundError:
        sys.path.insert(0, str(ROOT / ".svm_dependencies"))
        from mahotas.features import surf
    LOCAL_SURF = surf


def encode_png(image):
    success, data = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Cannot encode processed image")
    return data.tobytes()


def process_selected(task):
    """Apply the existing recipe; extract descriptors without fitting anything."""
    row, output_string = task
    output = Path(output_string)
    source = (ROOT / row["image_path"]).resolve()
    if not source.is_relative_to((ROOT / "Download data").resolve()) or not source.is_file():
        raise ValueError(f"Invalid public image path: {source}")
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Public source changed: {source}")
    original = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"Unreadable public image: {source}")
    hands = recipe.PP.detect_hands(original, recipe.HANDS)
    combined, preprocessed, info = recipe.render(original, hands)
    stem = f"{int(row['sample_rank']):02d}__{Path(row['image_path']).stem}"
    label = row["original_label"]
    assets = {
        "original_path": ("originals", original),
        "preprocessed_path": ("preprocessed", preprocessed),
        "surf_map_path": ("surf_map", combined[:, :, 2]),
        "skeleton_path": ("skeleton", combined[:, :, 1]),
        "feature_image_path": ("combined", combined),
    }
    record = dict(row, **info)
    for field, (folder, image) in assets.items():
        target = output / folder / label / f"{stem}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(encode_png(image))
        record[field] = target.relative_to(ROOT).as_posix()
    record["feature_png_sha256"] = recipe.file_hash(ROOT / record["feature_image_path"])
    heat_descriptors = LOCAL_SURF.surf(combined[:, :, 2], **SURF_OPTIONS).astype(np.float32)
    skeleton_descriptors = LOCAL_SURF.surf(combined[:, :, 1], **SURF_OPTIONS).astype(np.float32)
    descriptor_path = output / "surf_descriptors" / label / f"{stem}.npz"
    descriptor_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(descriptor_path, heatmap=heat_descriptors, skeleton=skeleton_descriptors)
    record.update(descriptor_path=descriptor_path.relative_to(ROOT).as_posix(),
                  heatmap_descriptors=len(heat_descriptors), skeleton_descriptors=len(skeleton_descriptors))
    return record


def save_cnn_inputs(output, records):
    images = np.stack([recipe.feature_array((ROOT / r["feature_image_path"]).read_bytes()) for r in records])
    target = output / "cnn_test_inputs.npz"
    np.savez_compressed(target, images=images,
                        labels=np.array([int(r["class_index"]) for r in records], dtype=np.int64),
                        original_labels=np.array([r["original_label"] for r in records]),
                        sample_ids=np.array([r["sample_id"] for r in records]),
                        channel_names=np.array(["SURF_heatmap", "MediaPipe_skeleton"]))


def prepare_presentation(output, records, class_counts, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    presentation = output / "presentation"
    presentation.mkdir(exist_ok=True)
    by_class = defaultdict(list)
    for row in records:
        by_class[row["original_label"]].append(row)
    rng = np.random.default_rng(seed + 1)
    digits = sorted(label for label in by_class if label.isdigit())
    letters = sorted(label for label in by_class if label.isalpha())
    selected_labels = sorted(rng.choice(digits, size=min(2, len(digits)), replace=False).tolist()
                             + rng.choice(letters, size=min(4, len(letters)), replace=False).tolist())
    examples = [by_class[label][int(rng.integers(len(by_class[label])))] for label in selected_labels]
    write_csv(presentation / "presentation_examples.csv", examples)
    colors = dict(background="#f4f6fb", ink="#182136", muted="#52617b", accent="#254db9")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": colors["ink"],
                         "axes.labelcolor": colors["ink"]})
    with PdfPages(presentation / "public_test_review.pdf") as pdf:
        fig, axes = plt.subplots(len(examples), 5, figsize=(15.5, 2.9 * len(examples)), facecolor=colors["background"])
        headers = ["Public original", "Preprocessed + landmarks", "SURF heat map", "Hand skeleton", "Combined features"]
        fields = ["original_path", "preprocessed_path", "surf_map_path", "skeleton_path", "feature_image_path"]
        for row_index, row in enumerate(examples):
            for column, field in enumerate(fields):
                ax = axes[row_index, column]
                pixels = cv2.imread(str(ROOT / row[field]), cv2.IMREAD_UNCHANGED)
                if pixels.ndim == 3:
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row_index == 0:
                    ax.set_title(headers[column], fontsize=12, fontweight="bold", pad=13)
                if column == 0:
                    ax.set_ylabel(f"Sign {row['original_label']}\n{Path(row['image_path']).name}", fontsize=11, labelpad=12)
                if column == 4:
                    ax.set_xlabel(f"{row['hands']} hand(s) | {row['surf_keypoints']} SURF points", fontsize=9)
        fig.suptitle("PUBLIC TEST SAMPLE  |  PREPROCESSING & FEATURES", fontsize=20, fontweight="bold", y=0.985)
        fig.text(0.5, 0.958, f"35 signs x 12 public images = 420 tests  |  Random seed {seed}  |  Clean labels", ha="center", fontsize=12)
        fig.text(0.5, 0.016, "Same image recipe as training  |  Red: SURF heat map; green: skeleton  |  Preparation only; training awaits approval", ha="center", fontsize=11)
        fig.subplots_adjust(top=0.92, bottom=0.055, left=0.075, right=0.985, hspace=0.25, wspace=0.1)
        fig.savefig(presentation / "preprocessing_and_features.png", dpi=145, facecolor=fig.get_facecolor())
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        fig, axes = plt.subplots(5, 7, figsize=(17, 11), facecolor=colors["background"])
        for ax, label in zip(axes.flat, sorted(by_class)):
            row = by_class[label][0]
            original = cv2.imread(str(ROOT / row["original_path"]))
            original = cv2.resize(original, (256, 256), interpolation=cv2.INTER_NEAREST)
            combined = cv2.imread(str(ROOT / row["feature_image_path"]))
            divider = np.full((256, 8, 3), 240, np.uint8)
            pair = np.concatenate([original, divider, combined], axis=1)
            ax.imshow(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{label}  |  original / features", fontsize=10, fontweight="bold")
            ax.axis("off")
        fig.suptitle("ALL 35 PUBLIC SIGNS  |  ONE SELECTED IMAGE PER SIGN", fontsize=19, fontweight="bold", y=0.98)
        fig.text(0.5, 0.018, "12 test images saved per sign; 420 total. Class 0 is absent from the public dataset.", ha="center", fontsize=12)
        fig.subplots_adjust(top=0.92, bottom=0.06, left=0.02, right=0.98, hspace=0.3, wspace=0.1)
        fig.savefig(presentation / "all_signs_preview.png", dpi=145, facecolor=fig.get_facecolor())
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(16, 7), facecolor=colors["background"])
        ax.set_facecolor(colors["background"])
        positions = np.arange(len(class_counts))
        ax.bar(positions - 0.2, [r["planned_training_images_per_noise"] for r in class_counts], width=0.4,
               color=colors["accent"], label="Planned training at each noise level: self-collected")
        bars = ax.bar(positions + 0.2, [r["public_test_images"] for r in class_counts], width=0.4,
                      color="#15a68a", label="Selected testing: public")
        ax.bar_label(bars, fontsize=8, padding=3)
        ax.set(xticks=positions, xticklabels=[r["sign"] for r in class_counts],
               ylim=(0, 76), xlabel="Sign", ylabel="Images per sign")
        ax.set_title("60 TRAINING IMAGES / SIGN  |  12 PUBLIC TEST IMAGES / SIGN", fontsize=19, fontweight="bold", pad=25)
        ax.legend(loc="upper center", frameon=False, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.5, 0.025, "Training: 2,160 samples at each of 0%, 10%, 20% noise. Testing: one shared clean set of 420 public images.", ha="center", fontsize=12)
        fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.97))
        fig.savefig(presentation / "train_test_counts.png", dpi=145, facecolor=fig.get_facecolor())
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)


def verify_outputs(output, records, source_hashes):
    counts = Counter(r["original_label"] for r in records)
    if len(records) != 420 or len(counts) != 35 or set(counts.values()) != {12}:
        raise ValueError("Expected exactly 12 tests for each of 35 public signs")
    if len({r["image_path"] for r in records}) != 420 or len({r["file_sha256"] for r in records}) != 420:
        raise ValueError("Duplicate public test files or contents")
    with np.load(output / "cnn_test_inputs.npz", allow_pickle=False) as archive:
        if archive["images"].shape != (420, 64, 64, 2) or archive["images"].dtype != np.uint8:
            raise ValueError("Incorrect CNN test input shape or dtype")
        for i, row in enumerate(records):
            if row["assigned_label"] != row["original_label"] or row["is_noisy"]:
                raise ValueError("Public test labels must stay clean")
            if recipe.file_hash(ROOT / row["image_path"]) != row["file_sha256"]:
                raise ValueError("Selected public original changed")
            bgr = cv2.imread(str(ROOT / row["feature_image_path"]))
            heat = cv2.imread(str(ROOT / row["surf_map_path"]), cv2.IMREAD_GRAYSCALE)
            skeleton = cv2.imread(str(ROOT / row["skeleton_path"]), cv2.IMREAD_GRAYSCALE)
            if bgr.shape != (256, 256, 3) or bgr[:, :, 0].any():
                raise ValueError("Invalid composite channels")
            if not np.array_equal(bgr[:, :, 2], heat) or not np.array_equal(bgr[:, :, 1], skeleton):
                raise ValueError("Composite does not preserve its feature layers")
            array = recipe.feature_array((ROOT / row["feature_image_path"]).read_bytes())
            if not np.array_equal(array, archive["images"][i]):
                raise ValueError("CNN tensor differs from saved feature PNG")
            if archive["labels"][i] != row["class_index"] or archive["sample_ids"][i] != row["sample_id"]:
                raise ValueError("CNN test labels/identities differ from manifest")
            with np.load(ROOT / row["descriptor_path"], allow_pickle=False) as descriptors:
                for key in ("heatmap", "skeleton"):
                    values = descriptors[key]
                    if values.shape != (row[f'{key}_descriptors'], 64) or not np.isfinite(values).all():
                        raise ValueError("Invalid SURF descriptors")
    for path, expected in source_hashes.items():
        if recipe.file_hash(ROOT / path) != expected:
            raise ValueError(f"Protected source metadata changed: {path}")
    report = dict(status="passed", public_test_images=420, signs=35, images_per_sign=12,
                  source_photographs_rehashed=420, clean_test_labels=True,
                  feature_channels_verified=True, cnn_inputs_verified=True,
                  local_surf_descriptors_verified=True, source_metadata_unchanged=True,
                  models_trained=False, vocabulary_fitted=False, predictions_generated=False)
    write_json(output / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()) or output == (ROOT / "results").resolve():
        parser.error("Use a separate output folder inside results")
    output.mkdir(parents=True, exist_ok=True)
    signature, recipe_sources = recipe.recipe_signature()
    validation_path = ROOT / "results/feature_input_run/feature_recipe_validation.json"
    validation = json.loads(validation_path.read_text())
    if validation["status"] != "passed" or validation["recipe_sha256"] != signature:
        raise ValueError("Existing training feature recipe must pass validation first")
    inventory_path = ROOT / "results/inspection/public_image_inventory.csv"
    own_manifest = ROOT / "results/feature_input_run/manifests/train_noise_0.csv"
    own = read_csv(own_manifest)
    own_counts = Counter(r["original_label"] for r in own)
    if len(own) != 2160 or len(own_counts) != 36 or set(own_counts.values()) != {60}:
        raise ValueError("Expected 60 self-collected samples for each of 36 signs")
    source_hashes = {**recipe_sources,
                     inventory_path.relative_to(ROOT).as_posix(): recipe.file_hash(inventory_path)}
    for folder in ("Label_Noise_Experiments", "results/feature_input_run/manifests", "results/manifests"):
        for path in sorted((ROOT / folder).glob("*.csv")):
            source_hashes[path.relative_to(ROOT).as_posix()] = recipe.file_hash(path)
    config = dict(seed=args.seed, test_images_per_sign=12, reference_training_images_per_sign=60,
                  test_ratio_relative_to_own_images=0.2, sample_from="full public inventory; without replacement per class",
                  recipe_sha256=signature, source_metadata_sha256=source_hashes,
                  descriptor_provider="mahotas SURF 1.4.19; existing 256x256 heat-map and skeleton channels separately",
                  surf_descriptor_options=SURF_OPTIONS, training_authorized=False,
                  code_sha256=recipe.file_hash(Path(__file__)))
    config_path = output / "preparation_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output already contains a different sample/configuration; use another folder")
    write_json(config_path, config)
    inventory = read_csv(inventory_path)
    selected = choose_public_sample(inventory, sorted(own_counts), seed=args.seed)
    selected_paths = {r["image_path"] for r in selected}
    if len(selected) != 420:
        raise ValueError("Expected 35 public signs with 12 test images each")
    selected_path = output / "manifests/public_test_files.csv"
    if selected_path.exists() and read_csv(selected_path) != [{k: str(v) for k, v in r.items()} for r in selected]:
        raise ValueError("Previously frozen public selection differs")
    write_csv(selected_path, selected)
    partition = [dict(image_path=r["path"], sign=r["class"], file_sha256=r["file_sha256"],
                      split="test" if r["path"] in selected_paths else "unused") for r in inventory]
    write_csv(output / "manifests/public_partition.csv", partition)
    public_counts = Counter(r["class"] for r in inventory if not r.get("error"))
    class_counts = [dict(sign=label, planned_training_images_per_noise=own_counts[label],
                         public_available=public_counts[label], public_test_images=12 if label in public_counts else 0,
                         public_unused=public_counts[label] - (12 if label in public_counts else 0))
                    for label in sorted(own_counts)]
    write_csv(output / "class_counts.csv", class_counts)
    print(f"FROZEN: {len(selected)} tests, 12 per sign, seed {args.seed}; 41,580 public images unused; training is paused", flush=True)
    context = multiprocessing.get_context("spawn")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=initialize_worker) as pool:
        tasks = ((row, str(output)) for row in selected)
        for index, record in enumerate(pool.map(process_selected, tasks, chunksize=4), 1):
            records.append(record)
            if index % 35 == 0:
                print(f"Preprocessed + extracted features: {index}/{len(selected)}", flush=True)
    write_csv(output / "manifests/processed_public_test.csv", records)
    save_cnn_inputs(output, records)
    prepare_presentation(output, records, class_counts, args.seed)
    verification = verify_outputs(output, records, source_hashes)
    summary = dict(status="prepared_awaiting_training_approval", seed=args.seed, public_images_total=len(inventory),
                   public_test_images=len(records), public_unused_images=len(inventory)-len(records),
                   public_signs=35, test_images_per_sign=12, unavailable_public_signs=sorted(set(own_counts)-set(public_counts)),
                   planned_training_images_per_noise=2160, planned_noise_levels=[0, 10, 20],
                   clean_test_labels=True, reuse_same_test_set_for_all_six_models=True,
                   hands_detected=dict(Counter(str(r["hands"]) for r in records)),
                   blank_skeletons=sum(r["blank_skeleton"] for r in records),
                   blank_heatmaps=sum(r["blank_heatmap"] for r in records),
                   heatmap_surf_descriptors=sum(r["heatmap_descriptors"] for r in records),
                   skeleton_surf_descriptors=sum(r["skeleton_descriptors"] for r in records),
                   failed_detections_kept=True, cnn_input_shape=[420, 64, 64, 2],
                   test_manifest_sha256=recipe.file_hash(selected_path), recipe_sha256=signature,
                   training_performed=False, vocabulary_fitted=False, verification=verification["status"])
    write_json(output / "preparation_summary.json", summary)
    print("PREPARATION COMPLETE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
