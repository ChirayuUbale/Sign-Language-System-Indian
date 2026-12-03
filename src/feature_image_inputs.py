"""Reproduce the existing feature-image recipe for the frozen public test files.

This module never supplies raw photographs to a classifier. Public photographs
are converted to the same red=SURF, green=skeleton, blue=0 PNG representation.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import argparse
import csv
import hashlib
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path, PureWindowsPath
import sqlite3
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/feature_input_run"
PP = HANDS = None


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def recipe_signature():
    names = ("src/feature_image_inputs.py", "src/preprocess_pipeline.py", "src/build_feature_inputs.py",
             "src/features/surf_detector.py", "src/crop_hands.py")
    hashes = {name: file_hash(ROOT / name) for name in names}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def initialize_worker():
    global PP, HANDS
    cv2.setNumThreads(1)
    from .crop_hands import create_hands_detector
    HANDS = create_hands_detector(2, 0.35)
    from . import preprocess_pipeline
    PP = preprocess_pipeline


def render(original, hands, preprocessed=None):
    from .build_feature_inputs import letterbox_mask, surf_heatmap
    from .features.surf_detector import detect_keypoints
    cropped, crop_x, crop_y, crop_method = PP.calculate_safe_crop(original, hands)
    image, scale, offset_x, offset_y = PP.preprocess_main_image(cropped)
    reconstructed = PP.draw_landmarks_on_image(image, hands, crop_x, crop_y, scale, offset_x, offset_y)
    if preprocessed is None:
        preprocessed = reconstructed
    skeleton = PP.draw_landmarks_on_image(np.zeros_like(preprocessed), hands, crop_x, crop_y, scale, offset_x, offset_y)
    mask = letterbox_mask(cropped.shape, scale, offset_x, offset_y)
    points = detect_keypoints(preprocessed, mask, threshold=400)
    heat = surf_heatmap(points, preprocessed.shape)
    bgr = np.stack([np.zeros_like(heat), skeleton, heat], axis=2)
    return bgr, reconstructed, dict(hands=len(hands), surf_keypoints=len(points), crop_method=crop_method,
                                    blank_skeleton=not bool(skeleton.any()), blank_heatmap=not bool(heat.any()))


def feature_array(payload):
    """Keep the two feature channels separate; never convert their PNG to gray."""
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape != (256, 256, 3) or bgr[:, :, 0].any():
        raise ValueError("Expected a 256x256 red/green feature composite with zero blue")
    resized = cv2.resize(bgr[:, :, [2, 1]], (64, 64), interpolation=cv2.INTER_AREA)
    return resized


def process_public(row):
    path = (ROOT / row["image_path"]).resolve()
    if not path.is_relative_to((ROOT / "Download data").resolve()):
        raise ValueError("Public feature generation received a non-public source")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Public photograph changed: {path}")
    original = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"Unreadable public image: {path}")
    hands = PP.detect_hands(original, HANDS)
    bgr, _, info = render(original, hands)
    success, encoded = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError("Cannot encode public feature image")
    blob = encoded.tobytes()
    info.update(image_path=row["image_path"], original_label=row["original_label"],
                source_file_sha256=row["file_sha256"], feature_png_sha256=hashlib.sha256(blob).hexdigest())
    return row["image_path"], blob, info


def validate_recipe(output):
    global PP
    from . import preprocess_pipeline
    PP = preprocess_pipeline
    rows = read_csv(ROOT / "results/inspection/source_catalog.csv")
    landmark_rows = read_csv(ROOT / "Preprocessed_Data_Final/mediapipe_landmarks.csv")
    landmarks = {Path(PureWindowsPath(r["image"]).as_posix()).with_suffix(".png").as_posix(): json.loads(r["landmarks_json"]) for r in landmark_rows}
    # One fixed example from every signer/class, plus cases with no detected hands.
    chosen = {}
    for row in rows:
        chosen.setdefault((row["signer"], row["original_label"]), row)
    probes = list(chosen.values())
    probes += [r for r in rows if not landmarks[r["sample_id"]]][:6]
    def inspect(row):
        original = cv2.imread(str(ROOT / row["raw_path"]))
        preprocessed = cv2.imread(str(ROOT / row["preprocessed_path"]), cv2.IMREAD_GRAYSCALE)
        actual, reconstructed, _ = render(original, landmarks[row["sample_id"]], preprocessed)
        expected = cv2.imread(str(ROOT / row["feature_path"]))
        difference = np.abs(actual[:, :, 2].astype(int) - expected[:, :, 2].astype(int))
        preprocessing_difference = np.abs(reconstructed.astype(int) - preprocessed.astype(int))
        return dict(sample_id=row["sample_id"], skeleton_exact=bool(np.array_equal(actual[:, :, 1], expected[:, :, 1])),
                    heat_exact=not bool(difference.any()), heat_max_difference=int(difference.max()),
                    heat_different_pixels=int((difference > 0).sum()), heat_mean_difference=float(difference.mean()),
                    preprocessing_exact=not bool(preprocessing_difference.any()),
                    preprocessing_mean_difference=float(preprocessing_difference.mean()))
    cv2.setNumThreads(1)
    print(f"VALIDATING feature generation on {len(probes)} existing training examples", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = []
        for index, result in enumerate(pool.map(inspect, probes), 1):
            checks.append(result)
            if index % 24 == 0:
                print(f"  feature recipe: {index}/{len(probes)}", flush=True)
    passed = all(r["skeleton_exact"] and r["heat_max_difference"] <= 1 and r["heat_different_pixels"] <= 16
                 and r["preprocessing_exact"] for r in checks)
    signature, sources = recipe_signature()
    report = dict(status="passed" if passed else "failed", recipe_sha256=signature, source_code_sha256=sources,
                  examples=len(checks), exact_heatmaps=sum(r["heat_exact"] for r in checks),
                  skeletons_all_exact=all(r["skeleton_exact"] for r in checks),
                  reconstructed_preprocessing_all_exact=all(r["preprocessing_exact"] for r in checks),
                  maximum_heat_pixel_difference=max(r["heat_max_difference"] for r in checks),
                  tolerance="At most 16 of 65,536 heat-map pixels may differ by 1/255 due to floating-point rounding; skeleton and preprocessing must be exact",
                  checks=checks)
    output.mkdir(parents=True, exist_ok=True)
    (output / "feature_recipe_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2), flush=True)
    if not passed:
        raise ValueError("Cannot reproduce existing features faithfully; public transformation is blocked")
    return report


def generate_public(output, workers):
    report = json.loads((output / "feature_recipe_validation.json").read_text())
    signature, _ = recipe_signature()
    if report["status"] != "passed" or report["recipe_sha256"] != signature:
        raise ValueError("Feature recipe must pass validation before public conversion")
    manifest = output / "manifests/public_test_files.csv"
    rows = read_csv(manifest)
    if len(rows) != 10000:
        raise ValueError("Expected the frozen 10,000-image public list")
    cache_path = output / "cache/public_feature_images.sqlite"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(cache_path) as database:
        database.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS features (path TEXT PRIMARY KEY, png BLOB NOT NULL, info TEXT NOT NULL)")
        identity = json.dumps(dict(recipe=signature, public_manifest=file_hash(manifest)), sort_keys=True)
        previous = database.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if previous and previous[0] != identity:
            raise ValueError("Public feature cache has a different recipe/file list")
        database.execute("INSERT OR REPLACE INTO metadata VALUES ('identity', ?)", (identity,))
        completed = {r[0] for r in database.execute("SELECT path FROM features")}
        remaining = [r for r in rows if r["image_path"] not in completed]
        print(f"PUBLIC FEATURES: {len(completed):,} cached, {len(remaining):,} remaining; {workers} workers", flush=True)
        started = time.perf_counter()
        if remaining:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=initialize_worker) as pool:
                for index, (path, blob, info) in enumerate(pool.map(process_public, remaining, chunksize=4), 1):
                    database.execute("INSERT INTO features VALUES (?, ?, ?)", (path, blob, json.dumps(info)))
                    if index % 50 == 0:
                        database.commit()
                    if index % 100 == 0:
                        print(f"  public features {len(completed)+index:,}/10,000 | {time.perf_counter()-started:.0f}s", flush=True)
                database.commit()
        info = [json.loads(row[0]) for row in database.execute("SELECT info FROM features ORDER BY path")]
        if len(info) != 10000 or {r["image_path"] for r in info} != {r["image_path"] for r in rows}:
            raise ValueError("Incomplete public feature cache")
        write_rows(output / "public_feature_audit.csv", info)
        summary = dict(status="complete", images=len(info), recipe_sha256=signature,
                       blank_skeletons=sum(r["blank_skeleton"] for r in info),
                       blank_heatmaps=sum(r["blank_heatmap"] for r in info),
                       hands_detected={str(n): sum(r["hands"] == n for r in info) for n in (0, 1, 2)},
                       public_manifest_sha256=file_hash(manifest), elapsed_this_invocation_seconds=time.perf_counter()-started)
        (output / "public_feature_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        # Save a small, deterministic set of generated PNGs for visual inspection.
        preview = output / "public_feature_examples"
        preview.mkdir(exist_ok=True)
        by_class = {}
        for row in rows:
            by_class.setdefault(row["original_label"], row["image_path"])
        for label, path in by_class.items():
            blob = database.execute("SELECT png FROM features WHERE path=?", (path,)).fetchone()[0]
            (preview / f"{label}.png").write_bytes(blob)
        print("PUBLIC FEATURE GENERATION COMPLETE " + json.dumps(summary), flush=True)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase", choices=("validate", "public"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()):
        parser.error("Feature conversion outputs must stay within results")
    if args.phase == "validate":
        validate_recipe(output)
    else:
        generate_public(output, args.workers)


if __name__ == "__main__":
    main()
