"""Build label-noise datasets from paired SURF heat maps and skeleton images.

PNG channels are red=SURF, green=MediaPipe skeleton, blue=zero. Existing split
membership and noisy-label assignments are preserved. The replacement is built
and verified before the previous label-noise output is removed.
"""

from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import random
import shutil
import stat
import tempfile
import time
import uuid

from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
FEATURE_FOLDER = ROOT / "Feature_Inputs"
OUTPUT_FOLDER = ROOT / "Label_Noise_Experiments"
NOISE_LEVELS = (0, 10, 20)
TEST_SIZE = 0.30
RANDOM_SEED = 42
REPRESENTATION = "surf_heatmap+skeleton"
CSV_FIELDS = (
    "image_path", "signer", "original_label", "assigned_label", "is_noisy",
    "sample_id", "surf_map_path", "skeleton_path", "input_representation",
)


def feature_samples():
    surf_root = FEATURE_FOLDER / "surf_map"
    skeleton_root = FEATURE_FOLDER / "skeleton"
    surf = {p.relative_to(surf_root).as_posix() for p in surf_root.rglob("*.png") if p.is_file()}
    skeleton = {p.relative_to(skeleton_root).as_posix() for p in skeleton_root.rglob("*.png") if p.is_file()}
    if not surf or surf != skeleton:
        raise ValueError("Every SURF map must have exactly one matching skeleton PNG.")
    samples = {}
    for sample_id in sorted(surf):
        parts = Path(sample_id).parts
        if len(parts) != 3:
            raise ValueError(f"Expected <signer>/<label>/<image>.png: {sample_id}")
        signer, label, _ = parts
        samples[sample_id] = {"sample_id": sample_id, "signer": signer, "original_label": label}
    if len({s["original_label"] for s in samples.values()}) < 2:
        raise ValueError("Label noise requires at least two classes.")
    return samples


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def sample_id_from_row(row):
    if row.get("sample_id"):
        return row["sample_id"]
    stem = PureWindowsPath(row["image_path"]).stem.split("__")[-1]
    return f"{row['signer']}/{row['original_label']}/{stem}.png"


def split_samples(samples):
    train_path = OUTPUT_FOLDER / "train_noise_0.csv"
    test_path = OUTPUT_FOLDER / "test_clean.csv"
    if train_path.exists() or test_path.exists():
        if not (train_path.is_file() and test_path.is_file()):
            raise ValueError("Both existing clean split CSVs are needed to preserve membership.")
        splits = []
        for path in (train_path, test_path):
            existing = read_csv(path)
            if any(r["original_label"] != r["assigned_label"] or r["is_noisy"] != "False" for r in existing):
                raise ValueError(f"Expected clean labels in {path.name}")
            splits.append([samples[sample_id_from_row(r)] for r in existing])
        train, test = splits
        reused = True
    else:
        from sklearn.model_selection import train_test_split

        ordered = list(samples.values())
        train, test = train_test_split(
            ordered, test_size=TEST_SIZE, random_state=RANDOM_SEED,
            stratify=[f"{s['signer']}_{s['original_label']}" for s in ordered],
        )
        reused = False
    train_ids = [s["sample_id"] for s in train]
    test_ids = [s["sample_id"] for s in test]
    if (not train or not test or len(set(train_ids)) != len(train_ids)
            or len(set(test_ids)) != len(test_ids) or set(train_ids) & set(test_ids)
            or set(train_ids) | set(test_ids) != set(samples)):
        raise ValueError("Split membership must cover all feature samples exactly once.")
    return train, test, reused


def build_plans(samples, train, test):
    labels = sorted({s["original_label"] for s in samples.values()})
    rng = random.Random(RANDOM_SEED)
    indices = list(range(len(train)))
    rng.shuffle(indices)
    wrong_labels = {
        i: rng.choice([label for label in labels if label != train[i]["original_label"]])
        for i in indices
    }
    plans = {}
    for level in NOISE_LEVELS:
        name = f"train_noise_{level}"
        selected = set(indices[:round(len(train) * level / 100)])
        plans[name] = [
            dict(sample, assigned_label=wrong_labels[i] if i in selected else sample["original_label"],
                 is_noisy=i in selected)
            for i, sample in enumerate(train)
        ]
        # Preserve previous assignments even if their random ordering differs.
        old_path = OUTPUT_FOLDER / f"{name}.csv"
        if old_path.is_file():
            old = read_csv(old_path)
            old_by_id = {sample_id_from_row(r): r for r in old}
            if len(old_by_id) != len(old) or set(old_by_id) != {s["sample_id"] for s in train}:
                raise ValueError(f"Training sample membership differs in {old_path.name}")
            for record in plans[name]:
                previous = old_by_id[record["sample_id"]]
                assigned = previous["assigned_label"]
                noisy = assigned != record["original_label"]
                if assigned not in labels or (previous["is_noisy"] == "True") != noisy:
                    raise ValueError(f"Invalid noisy-label record in {old_path.name}")
                record.update(assigned_label=assigned, is_noisy=noisy)
        if sum(r["is_noisy"] for r in plans[name]) != round(len(train) * level / 100):
            raise ValueError(f"Incorrect number of noisy labels in {name}")
    plans["test_clean"] = [dict(s, assigned_label=s["original_label"], is_noisy=False) for s in test]
    noise10 = {r["sample_id"]: r["assigned_label"] for r in plans["train_noise_10"] if r["is_noisy"]}
    noise20 = {r["sample_id"]: r["assigned_label"] for r in plans["train_noise_20"] if r["is_noisy"]}
    if any(noise20.get(key) != value for key, value in noise10.items()):
        raise ValueError("10% noisy samples and assignments must be a subset of the 20% version.")
    return plans


def combined_png(sample_id):
    with Image.open(FEATURE_FOLDER / "surf_map" / sample_id) as heatmap:
        with Image.open(FEATURE_FOLDER / "skeleton" / sample_id) as skeleton:
            if heatmap.mode != "L" or skeleton.mode != "L" or heatmap.size != skeleton.size:
                raise ValueError(f"Feature pair must have matching grayscale dimensions: {sample_id}")
            if heatmap.size != (256, 256):
                raise ValueError(f"Expected 256x256 feature images: {sample_id}")
            combined = Image.merge("RGB", (heatmap, skeleton, Image.new("L", heatmap.size, 0)))
            stream = BytesIO()
            combined.save(stream, format="PNG")
            return stream.getvalue()


def destination_for(split, row):
    original_name = Path(row["sample_id"]).name
    if split == "test_clean":
        return Path("Test_Clean") / row["assigned_label"] / f"{row['signer']}__{original_name}"
    level = split.removeprefix("train_noise_")
    name = f"{row['signer']}__{row['original_label']}__{original_name}"
    return Path(f"Noise_{level}") / "train" / row["assigned_label"] / name


def write_csv(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_dataset(stage, plans):
    cache = {}
    for split, records in plans.items():
        csv_records = []
        for row in records:
            sample_id = row["sample_id"]
            if sample_id not in cache:
                cache[sample_id] = combined_png(sample_id)
            relative = destination_for(split, row)
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(cache[sample_id])
            csv_records.append(dict(
                row, image_path=(Path(OUTPUT_FOLDER.name) / relative).as_posix(),
                surf_map_path=(Path("Feature_Inputs/surf_map") / sample_id).as_posix(),
                skeleton_path=(Path("Feature_Inputs/skeleton") / sample_id).as_posix(),
                input_representation=REPRESENTATION,
            ))
        write_csv(stage / f"{split}.csv", CSV_FIELDS, csv_records)
        print(f"Built {split}: {len(records)} combined images, {sum(r['is_noisy'] for r in records)} wrong labels", flush=True)
    return cache


def write_charts(stage, plans, cache):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_count = len(plans["train_noise_0"])
    test_count = len(plans["test_clean"])
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["Training", "Testing"], [train_count, test_count])
    ax.bar_label(bars, padding=3)
    ax.set(title="SURF heat map + skeleton: train/test split", ylabel="Images")
    ax.set_ylim(0, train_count * 1.15)
    fig.tight_layout()
    fig.savefig(stage / "train_test_split.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    wrong = [sum(r["is_noisy"] for r in plans[f"train_noise_{level}"]) for level in NOISE_LEVELS]
    correct = [train_count - count for count in wrong]
    positions = list(range(len(NOISE_LEVELS)))
    for offset, values, label in ((-0.18, correct, "Correct labels"), (0.18, wrong, "Wrong labels")):
        bars = ax.bar([x + offset for x in positions], values, width=0.36, label=label)
        ax.bar_label(bars, padding=3)
    ax.set(xticks=positions, xticklabels=[f"{n}%" for n in NOISE_LEVELS],
           ylabel="Training images", title="SURF heat map + skeleton: label noise")
    ax.set_ylim(0, train_count * 1.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(stage / "label_noise_comparison.png", dpi=160)
    plt.close(fig)

    noisy = [r for r in plans["train_noise_20"] if r["is_noisy"]]
    examples = random.Random(RANDOM_SEED).sample(noisy, min(12, len(noisy)))
    if examples:
        fig, axes = plt.subplots(3, 4, figsize=(12, 10))
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, examples):
            with Image.open(BytesIO(cache[row["sample_id"]])) as image:
                ax.imshow(image)
            ax.set_title(f"{row['signer']} | true: {row['original_label']} | assigned: {row['assigned_label']}", fontsize=9)
        fig.suptitle("20% label noise | red: SURF heat map | green: skeleton")
        fig.tight_layout()
        fig.savefig(stage / "noisy_image_examples.png", dpi=160)
        plt.close(fig)

    examples = random.Random(RANDOM_SEED).sample(sorted(cache), min(4, len(cache)))
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)), squeeze=False)
    for axes_row, sample_id in zip(axes, examples):
        with Image.open(BytesIO(cache[sample_id])) as image:
            red, green, _ = image.split()
            for ax, layer, title in zip(axes_row, (red, green, image), ("SURF heat map", "MediaPipe skeleton", "Combined input")):
                ax.imshow(layer, cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{title}\n{sample_id}", fontsize=9)
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(stage / "feature_fusion_preview.png", dpi=160)
    plt.close(fig)


def verify_dataset(stage, plans, cache):
    expected_paths = set()
    for split, records in plans.items():
        saved = read_csv(stage / f"{split}.csv")
        if len(saved) != len(records):
            raise ValueError(f"CSV row count does not match {split}")
        for row, csv_row in zip(records, saved):
            relative = destination_for(split, row)
            expected_paths.add(relative)
            if (stage / relative).read_bytes() != cache[row["sample_id"]]:
                raise ValueError(f"Saved feature image differs: {relative}")
            if (csv_row["image_path"] != (Path(OUTPUT_FOLDER.name) / relative).as_posix()
                    or csv_row["assigned_label"] != row["assigned_label"]
                    or csv_row["is_noisy"] != str(row["is_noisy"])):
                raise ValueError(f"Saved CSV metadata differs: {relative}")
    actual_paths = {p.relative_to(stage) for name in ("Noise_0", "Noise_10", "Noise_20", "Test_Clean")
                    for p in (stage / name).rglob("*.png")}
    if actual_paths != expected_paths:
        raise ValueError("Saved image files do not exactly match split records.")
    print(f"Verified all {len(expected_paths)} saved images and their CSV labels.", flush=True)


def checked_output_path(path, prefix):
    resolved = path.resolve()
    if resolved.parent != ROOT or resolved != ROOT / path.name or not path.name.startswith(prefix):
        raise ValueError(f"Refusing to replace or remove a path outside the output location: {path}")
    return resolved


def retry_file_operation(operation):
    """Allow short-lived Windows sharing locks from sync/indexing to clear."""
    for attempt in range(12):
        try:
            return operation()
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 11:
                raise
            time.sleep(1)


def remove_build_folder(path, prefix):
    path = checked_output_path(path, prefix)

    def clear_readonly(function, filename, error_info):
        target = Path(filename)
        if not target.stat().st_mode & stat.S_IWRITE:
            target.chmod(target.stat().st_mode | stat.S_IWRITE)
            function(filename)
        else:
            raise error_info[1]

    retry_file_operation(lambda: shutil.rmtree(path, onerror=clear_readonly) if path.exists() else None)


def replace_output(stage):
    destination = checked_output_path(OUTPUT_FOLDER, "Label_Noise_Experiments")
    stage = checked_output_path(stage, ".label-noise-build-")
    backup = checked_output_path(ROOT / f".label-noise-backup-{uuid.uuid4().hex}", ".label-noise-backup-")
    had_previous = destination.exists()
    if had_previous:
        retry_file_operation(lambda: destination.rename(backup))
    try:
        retry_file_operation(lambda: stage.rename(destination))
    except OSError:
        if had_previous:
            retry_file_operation(lambda: backup.rename(destination))
        raise
    if had_previous:
        remove_build_folder(backup, ".label-noise-backup-")


def main():
    samples = feature_samples()
    train, test, reused = split_samples(samples)
    plans = build_plans(samples, train, test)
    print(f"Source: paired SURF heat maps + MediaPipe skeletons ({len(samples)} samples)", flush=True)
    print(f"Training: {len(train)} | testing: {len(test)} | reused existing split: {reused}", flush=True)
    stage = Path(tempfile.mkdtemp(prefix=".label-noise-build-", dir=ROOT))
    try:
        cache = write_dataset(stage, plans)
        summary = [dict(noise_level=level, training_images=len(train),
                        correct_labels=len(train) - sum(r["is_noisy"] for r in plans[f"train_noise_{level}"]),
                        incorrect_labels=sum(r["is_noisy"] for r in plans[f"train_noise_{level}"]),
                        test_images=len(test)) for level in NOISE_LEVELS]
        write_csv(stage / "noise_summary.csv", tuple(summary[0]), summary)
        metadata = {
            "input_representation": REPRESENTATION,
            "image_size": [256, 256],
            "png_channels": {"red": "surf_heatmap", "green": "mediapipe_skeleton", "blue": "unused_zero"},
            "cnn_channels": ["surf_heatmap", "mediapipe_skeleton"],
            "random_seed": RANDOM_SEED, "test_fraction": len(test) / len(samples),
            "reused_existing_split": reused, "noise_levels": list(NOISE_LEVELS),
            "source_samples": len(samples), "training_samples": len(train), "test_samples": len(test),
            "images_per_signer": dict(Counter(s["signer"] for s in samples.values())),
            "validation_set": "not created",
            "split_protocol": "signer-and-label stratified; signers shared across train and test",
            "evaluation_note": "Preserves existing split, including known duplicate-original overlap. This is not a signer-independent evaluation.",
        }
        (stage / "dataset_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        write_charts(stage, plans, cache)
        verify_dataset(stage, plans, cache)
        replace_output(stage)
    finally:
        if stage.exists():
            remove_build_folder(stage, ".label-noise-build-")
    print(f"Replaced previous label-noise images with verified SURF+skeleton images: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
