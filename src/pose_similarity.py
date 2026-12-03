"""Compare hand landmarks while allowing reflection and modest camera rotation.

The score is for selecting visually comparable examples, not for predicting a
sign. A 2D landmark comparison cannot establish semantic equivalence.
"""

from collections import defaultdict
import math
import random

import numpy as np


def normalize_points(points):
    """Center and scale one or two complete hands without changing their shape."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite two-dimensional landmark points")
    centered = array - array.mean(axis=0)
    size = np.linalg.norm(centered)
    if size < 1e-12:
        raise ValueError("Cannot normalize degenerate landmarks")
    return centered / size


def hand_points(hands):
    """Convert MediaPipe point dictionaries into one or two 21-by-2 arrays."""
    if len(hands) not in (1, 2):
        return None
    try:
        points = np.array([[[point["x"], point["y"]] for point in hand] for hand in hands], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if points.shape != (len(hands), 21, 2) or not np.isfinite(points).all():
        return None
    return points


def pack_references(references):
    """Create arrays indexed by class and detected-hand count."""
    grouped = defaultdict(lambda: defaultdict(list))
    singles = defaultdict(list)
    for row in references:
        hands = hand_points(row["hands"])
        if hands is None:
            continue
        try:
            full = normalize_points(hands.reshape(-1, 2))
            individual = [normalize_points(hand) for hand in hands]
        except ValueError:
            continue
        grouped[row["label"]][len(hands)].append((row["sample_id"], full))
        for index, points in enumerate(individual):
            singles[row["label"]].append((f"{row['sample_id']}#hand{index}", points))

    def pack(items):
        return {"ids": [item[0] for item in items], "points": np.stack([item[1] for item in items])}

    result = {}
    for label in grouped:
        result[label] = {"full": {count: pack(items) for count, items in grouped[label].items()},
                         "single": pack(singles[label])}
    return result


def _best_alignment(candidate, references, max_degrees, allow_swap=False):
    """Fit translation/scale plus mirror and a rotation bounded to +/- max_degrees."""
    if not 0 <= max_degrees <= 180:
        raise ValueError("Rotation bound must be between 0 and 180 degrees")
    ref = references["points"]
    bound = math.radians(max_degrees)
    best = None
    for reflected in (False, True):
        mirrored = candidate.copy()
        if reflected:
            mirrored[:, 0] *= -1
        for swapped in ((False, True) if allow_swap else (False,)):
            current = np.concatenate((mirrored[21:], mirrored[:21])) if swapped else mirrored
            a = np.einsum("ij,j->i", ref[:, :, 0], current[:, 0]) + np.einsum("ij,j->i", ref[:, :, 1], current[:, 1])
            b = np.einsum("ij,j->i", ref[:, :, 1], current[:, 0]) - np.einsum("ij,j->i", ref[:, :, 0], current[:, 1])
            angles = np.clip(np.arctan2(b, a), -bound, bound)
            similarities = a * np.cos(angles) + b * np.sin(angles)
            index = int(np.argmax(similarities))
            similarity = float(similarities[index])
            if best is None or similarity > best["similarity"]:
                best = dict(similarity=similarity, reference_id=references["ids"][index],
                            reflected=reflected, rotation_degrees=float(np.degrees(angles[index])),
                            swapped_hands=swapped)
    best["distance"] = math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, best.pop("similarity"))))
    return best


def match_pose(hands, label, references, max_degrees=20):
    """Find the closest same-label reference; partial matches are flagged.

    Full matches use both hands when both detectors see two hands. If the
    detected hand counts differ, compare individual hands as a weaker fallback.
    """
    points = hand_points(hands)
    if points is None or label not in references:
        return None
    try:
        full = normalize_points(points.reshape(-1, 2))
        if len(points) in references[label]["full"]:
            result = _best_alignment(full, references[label]["full"][len(points)], max_degrees,
                                     allow_swap=len(points) == 2)
            result["match_type"] = "full"
            return result
        alternatives = []
        for hand in points:
            item = _best_alignment(normalize_points(hand), references[label]["single"], max_degrees)
            item["match_type"] = "partial"
            alternatives.append(item)
        return min(alternatives, key=lambda item: item["distance"])
    except ValueError:
        return None


def balanced_quotas(labels, total, seed):
    """Spread an exact total as evenly as possible, with seeded extra labels."""
    labels = sorted(set(labels))
    if not labels or total < len(labels):
        raise ValueError("Each requested class needs at least one test image")
    base, extra = divmod(total, len(labels))
    selected = set(random.Random(seed).sample(labels, extra))
    return {label: base + int(label in selected) for label in labels}


def choose_matches(rows, quotas):
    """Select same-label pose matches without consulting any model predictions."""
    chosen = []
    for label, count in sorted(quotas.items()):
        eligible = [row for row in rows if row["original_label"] == label
                    and row.get("match_type") in ("full", "partial")]
        eligible.sort(key=lambda row: (row["match_type"] != "full", float(row["distance"]), row["image_path"]))
        if len(eligible) < count:
            raise ValueError(f"Only {len(eligible)} pose matches for {label}; need {count}")
        chosen.extend(eligible[:count])
    return chosen
