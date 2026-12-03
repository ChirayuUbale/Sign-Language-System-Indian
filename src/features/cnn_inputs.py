"""Load SURF heat-map and skeleton layers from combined label-noise PNGs."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "Feature_Inputs"
SPLIT_DIR = ROOT / "Label_Noise_Experiments"
SPLITS = ("train_noise_0", "train_noise_10", "train_noise_20", "test_clean")
CHANNEL_NAMES = ("surf_heatmap", "mediapipe_skeleton")


def load_split(csv_path, size=100):
    """Return uint8 X (N, size, size, 2), assigned labels, and per-image info.

    PNG storage is red=SURF, green=skeleton, blue=zero. OpenCV reads BGR,
    so select channels 2 and 1. Grayscale loading would mix the features.
    """
    if size < 1:
        raise ValueError("Input size must be positive")
    images, labels = [], []
    info = {"signer": [], "stem": [], "original_label": [], "is_noisy": [], "sample_id": []}

    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("input_representation") != "surf_heatmap+skeleton":
                raise ValueError("Rebuild combined datasets with src/create_labelnnoise.py first")
            path = Path(row["image_path"])
            if not path.is_absolute():
                path = ROOT / path
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise FileNotFoundError(path)
            if image.ndim != 3 or image.shape[2] != 3 or np.any(image[:, :, 0]):
                raise ValueError(f"Expected an RGB feature PNG with an unused blue channel: {path}")
            resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            images.append(resized[:, :, [2, 1]])
            labels.append(row["assigned_label"])
            info["signer"].append(row["signer"])
            info["stem"].append(Path(row["sample_id"]).stem)
            info["original_label"].append(row["original_label"])
            info["is_noisy"].append(row["is_noisy"] == "True")
            info["sample_id"].append(row["sample_id"])

    X = np.stack(images) if images else np.empty((0, size, size, 2), dtype=np.uint8)
    return X, np.array(labels), {k: np.array(v) for k, v in info.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true",
                        help="write Feature_Inputs/stacked_100/<split>.npz for every split")
    args = parser.parse_args()

    if not args.export:
        parser.print_help()
        return

    output = FEATURE_DIR / "stacked_100"
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        X, y, info = load_split(SPLIT_DIR / f"{split}.csv")
        np.savez_compressed(output / f"{split}.npz", X=X, y=y,
                            channel_names=np.array(CHANNEL_NAMES), **info)
        print(f"{split}: X={X.shape}, noisy labels={int(info['is_noisy'].sum())}")


if __name__ == "__main__":
    main()
