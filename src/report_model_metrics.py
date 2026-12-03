"""Export checked metrics and confusion matrices from the saved model predictions.

Run from the repository root: python -B -m src.report_model_metrics
"""

from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
import textwrap

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "isl-metrics-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from sklearn.metrics import (cohen_kappa_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/model_metrics"
TRAIN = ROOT / "results/bovw_linear_cnn_training"
LOCAL = ROOT / "results/local_holdout_evaluation/holdout"
PUBLIC = ROOT / "results/public_pose_matched_432"
CLASSES = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MODELS = (("bovw_linear_svm", "BoVW + linear SVM"), ("cnn", "CNN"))
LEVELS = (0, 10, 20)
SCOPES = (
    ("local_holdout", "Local holdout evaluation", LOCAL, "original_label", "matrix",
     "439 test files; evaluation copies fitted on 1,721 local files. Exact feature groups stay within one split. "
     "All three signers occur in both partitions; model settings were selected earlier using the full local dataset."),
    ("public_pose_matched", "Public pose-matched evaluation", PUBLIC, "true_label", "matrix",
     "432 public files across 30 signs; primary models fitted on all 2,160 local files. "
     "Selection used landmark similarity; these scores describe this selected subset, not the entire public dataset."),
    ("training_clean_labels", "Training diagnostics: original clean labels", TRAIN, "original_label", "original",
     "2,160 training files; primary full-data models. Predictions are compared with original clean labels. "
     "These are in-sample diagnostics, not test accuracy."),
    ("training_assigned_labels", "Training diagnostics: assigned training targets", TRAIN, "assigned_label", "assigned",
     "The same 2,160 training files and primary full-data models. Predictions are compared with the actual assigned "
     "targets, including intentionally corrupted labels. These are in-sample diagnostics, not test accuracy."),
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path, sources):
    sources[path.relative_to(ROOT).as_posix()] = file_hash(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_runs(sources):
    manifests = {level: read_csv(TRAIN / f"manifests/train_noise_{level}.csv", sources) for level in LEVELS}
    split = read_csv(LOCAL / "split.csv", sources)
    local_test = {r["sample_id"]: r for r in split if r["split"] == "test"}
    local_train = [r for r in split if r["split"] == "train"]
    public_test = read_csv(PUBLIC / "selection/test_manifest.csv", sources)
    clean = {r["sample_id"]: r["original_label"] for r in manifests[0]}
    expected_tables = {
        "local_holdout": read_csv(LOCAL / "metrics.csv", sources),
        "public_pose_matched": read_csv(PUBLIC / "metrics.csv", sources),
        "training": read_csv(TRAIN / "training_results.csv", sources),
    }
    require(len(local_test) == 439 and len(local_train) == 1721, "Unexpected local split.")
    require(len(public_test) == 432 and len(clean) == 2160, "Unexpected public or training sample count.")
    require(not ({r["group_sha256"] for r in local_test.values()} &
                 {r["group_sha256"] for r in local_train}), "Duplicate feature group crosses the local split.")
    for name in (TRAIN / "verification.json", LOCAL.parent / "verification.json", PUBLIC / "independent_verification.json"):
        sources[name.relative_to(ROOT).as_posix()] = file_hash(name)
        require(json.loads(name.read_text())["status"] == "passed", f"Saved model verification is missing: {name}")
    for name in (TRAIN / "models/bovw_vocabulary.joblib", LOCAL / "models/vocabulary.joblib"):
        sources[name.relative_to(ROOT).as_posix()] = file_hash(name)

    runs = []
    per_class = []
    for scope, title, base, truth_key, matrix_key, note in SCOPES:
        identities = None
        for stem, model_name in MODELS:
            for level in LEVELS:
                key = f"{stem}_noise_{level}"
                prediction_folder = "training_predictions" if base == TRAIN else "predictions"
                path = base / prediction_folder / f"{key}.csv"
                rows = read_csv(path, sources)
                identity_key = "image_path" if base == PUBLIC else "sample_id"
                ids = [r[identity_key] for r in rows]
                require(len(set(ids)) == len(ids), f"Duplicate prediction IDs: {path}")
                if identities is None:
                    identities = ids
                require(ids == identities, f"The six models use different sample ordering: {scope}")
                manifest = {r["sample_id"]: r for r in manifests[level]}
                if base == PUBLIC:
                    require(ids == [r["image_path"] for r in public_test], "Public predictions differ from the frozen selection.")
                    require(all(r[truth_key] == t["original_label"] == t["assigned_label"]
                                for r, t in zip(rows, public_test)), "Public clean labels changed.")
                    expected_count, training_count = 432, 2160
                    noisy_count = sum(r["assigned_label"] != r["original_label"] for r in manifest.values())
                elif base == LOCAL:
                    require(set(ids) == set(local_test), "Local predictions differ from the frozen holdout.")
                    require(all(r[truth_key] == clean[r["sample_id"]] == local_test[r["sample_id"]]["original_label"]
                                for r in rows), "Local clean labels changed.")
                    expected_count, training_count = 439, len(local_train)
                    noisy_count = sum(manifest[r["sample_id"]]["assigned_label"] != r["original_label"] for r in local_train)
                else:
                    require(set(ids) == set(manifest), "Training predictions differ from the training manifest.")
                    require(all(r["original_label"] == manifest[r["sample_id"]]["original_label"] and
                                r["assigned_label"] == manifest[r["sample_id"]]["assigned_label"] for r in rows),
                            "Training targets differ from the actual fit labels.")
                    expected_count, training_count = 2160, 2160
                    noisy_count = sum(r["assigned_label"] != r["original_label"] for r in rows)
                require(len(rows) == expected_count, f"Incorrect prediction count: {path}")
                for row in rows:
                    flags = (("correct_original", "original_label"), ("correct_assigned", "assigned_label")) if base == TRAIN else (("correct", truth_key),)
                    for flag, target in flags:
                        require(int(row[flag]) == int(row[target] == row["predicted_label"]), f"Incorrect saved correctness flag: {path}")

                truth = [r[truth_key] for r in rows]
                predicted = [r["predicted_label"] for r in rows]
                require(set(truth + predicted) <= set(CLASSES), f"Unknown class: {path}")
                matrix = confusion_matrix(truth, predicted, labels=CLASSES)
                matrix_path = base / "confusion_matrices" / f"{key}.npz"
                sources[matrix_path.relative_to(ROOT).as_posix()] = file_hash(matrix_path)
                with np.load(matrix_path, allow_pickle=False) as archive:
                    require(tuple(archive["classes"].tolist()) == CLASSES, "Saved confusion matrix class order differs.")
                    require(np.array_equal(matrix, archive[matrix_key]), f"Saved confusion matrix differs: {matrix_path}")
                support = matrix.sum(axis=1)
                predicted_support = matrix.sum(axis=0)
                tp = matrix.diagonal()
                fp, fn = predicted_support - tp, support - tp
                tn = len(rows) - tp - fp - fn
                divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
                precision, recall = divide(tp, tp + fp), divide(tp, tp + fn)
                f1 = divide(2 * tp, 2 * tp + fp + fn)
                specificity = divide(tn, tn + fp)
                sklearn_values = precision_recall_fscore_support(truth, predicted, labels=CLASSES, zero_division=0)
                for actual, expected in zip((precision, recall, f1, support), sklearn_values):
                    require(np.allclose(actual, expected, atol=1e-14, rtol=0), "Independent metric calculation differs from scikit-learn.")
                present = support > 0
                weighted = support / len(rows)
                accuracy = float(tp.sum() / len(rows))
                suffix = "pt" if stem == "cnn" else "joblib"
                model_path = (LOCAL if base == LOCAL else TRAIN) / "models" / f"{key}.{suffix}"
                sources[model_path.relative_to(ROOT).as_posix()] = file_hash(model_path)
                summary = dict(scope=scope, model=model_name, noise_level=level, samples=len(rows),
                               training_images=training_count, noisy_training_labels=noisy_count,
                               actual_training_noise=noisy_count / training_count, correct=int(tp.sum()),
                               accuracy=accuracy, macro_precision=float(precision[present].mean()),
                               macro_recall=float(recall[present].mean()), macro_f1=float(f1[present].mean()),
                               weighted_precision=float(precision @ weighted), weighted_recall=float(recall @ weighted),
                               weighted_f1=float(f1 @ weighted), micro_precision=accuracy, micro_recall=accuracy,
                               micro_f1=accuracy, balanced_accuracy=float(recall[present].mean()),
                               macro_specificity=float(specificity[present].mean()),
                               matthews_correlation=float(matthews_corrcoef(truth, predicted)),
                               cohen_kappa=float(cohen_kappa_score(truth, predicted, labels=CLASSES)),
                               supported_classes=int(present.sum()), output_classes=len(CLASSES),
                               predictions_into_unsupported_classes=int(predicted_support[~present].sum()),
                               predictions_file=path.relative_to(ROOT).as_posix(),
                               model_file=model_path.relative_to(ROOT).as_posix())
                table = expected_tables[scope if base != TRAIN else "training"]
                expected = next(r for r in table if r["model"] == model_name and int(r["noise_level"]) == level)
                accuracy_key = ("original_label_accuracy" if truth_key == "original_label" else "assigned_label_accuracy") if base == TRAIN else "accuracy"
                f1_key = ("original_macro_f1" if truth_key == "original_label" else "assigned_macro_f1") if base == TRAIN else "macro_f1"
                require(abs(accuracy - float(expected[accuracy_key])) < 1e-12, "Accuracy differs from the verified experiment.")
                require(abs(summary["macro_f1"] - float(expected[f1_key])) < 1e-12, "Macro F1 differs from the verified experiment.")
                if base != TRAIN:
                    require(summary["correct"] == int(expected["correct"]), "Correct prediction count differs.")
                if base == LOCAL:
                    require(noisy_count == int(expected["noisy_train_labels"]) and training_count == int(expected["train_images"]),
                            "Actual noisy training-label count differs from the fitted evaluation model.")
                for i, label in enumerate(CLASSES):
                    per_class.append(dict(scope=scope, model=model_name, noise_level=level, sign=label,
                                          precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                                          specificity=float(specificity[i]), support=int(support[i]),
                                          predicted_support=int(predicted_support[i]), tp=int(tp[i]), fp=int(fp[i]),
                                          fn=int(fn[i]), tn=int(tn[i]), included_in_macro=int(present[i]),
                                          precision_defined=int(predicted_support[i] > 0), recall_defined=int(present[i])))
                runs.append(dict(summary=summary, matrix=matrix, title=title, note=note, stem=stem,
                                 output_key=f"{scope}__{key}"))
    return runs, per_class


def comparison_figure(runs):
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=(0.09, 1, 1, 0.56))
    colors = ("#3157A4", "#008575")
    for index, (key, title) in enumerate((("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
                                         ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1-score"))):
        ax = fig.add_subplot(grid[1 + index // 2, index % 2])
        x = np.arange(3)
        for offset, (stem, label), color in zip((-0.18, 0.18), MODELS, colors):
            values = [100 * next(r["summary"][key] for r in runs if r["stem"] == stem and r["summary"]["noise_level"] == level) for level in LEVELS]
            ax.bar(x + offset, values, width=0.34, color=color, label=label)
        ax.set(title=title, xticks=x, xticklabels=["0%", "10%", "20%"], ylim=(0, 105),
               ylabel="Score (%)", xlabel="Nominal training-label noise")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if index == 0:
            handles, labels = ax.get_legend_handles_labels()
    legend = fig.add_subplot(grid[0, :])
    legend.axis("off")
    legend.legend(handles, labels, loc="center", ncol=2, frameon=False, fontsize=10)
    ax = fig.add_subplot(grid[3, :])
    ax.axis("off")
    cells = [[r["summary"]["model"], f"{r['summary']['noise_level']}%",
              *[f"{100*r['summary'][key]:.2f}%" for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]] for r in runs]
    table = ax.table(cellText=cells, colLabels=("Model", "Noise", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"),
                     cellLoc="center", colWidths=(0.24, 0.09, 0.15, 0.18, 0.18, 0.16), loc="upper center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#DEE3EA")
        if row == 0:
            cell.set_facecolor("#E9EFF6")
            cell.set_text_props(weight="bold")
    fig.suptitle(runs[0]["title"], fontsize=17, fontweight="bold")
    fig.supxlabel(textwrap.fill(runs[0]["note"], 155), fontsize=9)
    return fig


def confusion_figure(run, maximum_count):
    matrix = run["matrix"]
    support = matrix.sum(axis=1)
    normalized = np.divide(100 * matrix, support[:, None], out=np.zeros_like(matrix, dtype=float), where=support[:, None] != 0)
    mask = np.broadcast_to(support[:, None] == 0, matrix.shape)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#E3E6EA")
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
    for ax, values, vmax, title in zip(axes, (matrix, normalized), (maximum_count, 100),
                                      ("Counts", "Within each true class (%)")):
        plotted = ax.imshow(np.ma.array(values, mask=mask), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set(xticks=np.arange(36), xticklabels=CLASSES, yticks=np.arange(36), yticklabels=CLASSES,
               xlabel="Predicted sign", ylabel="True sign", title=title)
        ax.tick_params(axis="both", labelsize=7, length=0)
        ax.set_xticks(np.arange(-0.5, 36, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 36, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.35)
        ax.tick_params(which="minor", bottom=False, left=False)
        for y, x in zip(*np.nonzero(matrix)):
            value = values[y, x]
            label = str(int(value)) if title == "Counts" else f"{value:.0f}"
            ax.text(x, y, label, ha="center", va="center", fontsize=6.2,
                    color="white" if value > vmax * 0.55 else "#162033")
        fig.colorbar(plotted, ax=ax, shrink=0.77, pad=0.02)
    summary = run["summary"]
    fig.suptitle(f"{run['title']}\n{summary['model']} | {summary['noise_level']}% label noise | "
                 f"accuracy {100*summary['accuracy']:.2f}% | macro F1 {summary['macro_f1']:.4f}",
                 fontsize=15, fontweight="bold")
    fig.supxlabel("Rows are true labels; columns are predictions. Blank white cells are zero. Gray rows have no true examples.\n" +
                  textwrap.fill(run["note"], 190), fontsize=9)
    return fig


def write_readme(runs):
    lines = ["# Model classification metrics", "",
             "Computed from the saved, previously replayed SVM and CNN predictions at 0%, 10%, and 20% training-label noise.", "",
             "- `model_metrics_report.pdf`: comparison tables and count/normalized confusion matrices for all 24 model/scope combinations.",
             "- `metrics_summary.csv`: accuracy, macro/weighted/micro precision, recall and F1, balanced accuracy, specificity, MCC, and Cohen's kappa.",
             "- `per_class_metrics.csv`: all 36 signs, precision/recall/F1/specificity, support, predicted support, TP/FP/FN/TN, and averaging flags.",
             "- `confusion_matrices/`: 300-DPI PNGs and numeric CSV matrices. Rows are true labels and columns are predictions, in 0-9 then A-Z order.",
             "- `comparisons/`: four metric comparison charts with exact percentages.",
             "- `provenance.json`: source/model checksums and completed consistency checks.", "",
             "Rebuild from the repository root with `python -B -m src.report_model_metrics`.", "",
             "## Metric definitions", "",
             "Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN); specificity = TN/(TN+FP). "
             "Counts use one-vs-rest comparisons for each sign. Undefined divisions are set to zero; per-class flags distinguish missing support or predictions. "
             "Macro scores average classes with true examples. Weighted scores use true-class support. Micro scores include all 36 output classes and equal accuracy for single-label classification. "
             "The public macro average therefore covers 30 supported signs; predictions into the other six output signs remain errors. "
             "F1 is averaged after computing it for each class; it is not computed from averaged precision and recall. "
             "CSV scores are fractions, while charts/tables show percentages. Metrics count files, including within-partition duplicates; they are not group-weighted estimates.", ""]
    for scope, title, _, _, _, note in SCOPES:
        lines += [f"## {title}", "", note, "", "| Model | Noise | Accuracy | Macro precision | Macro recall | Macro F1 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for run in runs:
            r = run["summary"]
            if r["scope"] == scope:
                lines.append(f"| {r['model']} | {r['noise_level']}% | " +
                             " | ".join(f"{100*r[key]:.2f}%" for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")) + " |")
        lines.append("")
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    sources = {Path(__file__).resolve().relative_to(ROOT).as_posix(): file_hash(Path(__file__))}
    runs, per_class = load_runs(sources)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for folder in ("confusion_matrices", "comparisons"):
        (OUTPUT / folder).mkdir(exist_ok=True)
    write_csv(OUTPUT / "metrics_summary.csv", [r["summary"] for r in runs])
    write_csv(OUTPUT / "per_class_metrics.csv", per_class)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "figure.facecolor": "white"})
    with PdfPages(OUTPUT / "model_metrics_report.pdf") as pdf:
        for scope, _, _, _, _, _ in SCOPES:
            subset = [r for r in runs if r["summary"]["scope"] == scope]
            fig = comparison_figure(subset)
            fig.savefig(OUTPUT / "comparisons" / f"{scope}.png", dpi=240)
            pdf.savefig(fig)
            plt.close(fig)
            maximum_count = max(int(r["matrix"].max()) for r in subset)
            for run in subset:
                fig = confusion_figure(run, maximum_count)
                fig.savefig(OUTPUT / "confusion_matrices" / f"{run['output_key']}.png", dpi=300)
                pdf.savefig(fig)
                plt.close(fig)
                rows = [dict(true_label=label, **{predicted: int(value) for predicted, value in zip(CLASSES, row)})
                        for label, row in zip(CLASSES, run["matrix"])]
                write_csv(OUTPUT / "confusion_matrices" / f"{run['output_key']}.csv", rows)
            print(f"Exported {scope}: six models, metrics and confusion matrices.", flush=True)
    write_readme(runs)
    for name, expected in sources.items():
        require(file_hash(ROOT / name) == expected, f"Input changed during report generation: {name}")
    provenance = dict(status="passed", models_per_scope=6, scopes=4, confusion_matrices=24,
                      per_class_rows=len(per_class), class_order=list(CLASSES), undefined_division=0,
                      macro_average="classes with true examples; 36 local/training, 30 public",
                      checks=["prediction IDs and targets match frozen manifests", "correctness flags recomputed",
                              "all saved 36x36 confusion matrices reproduced", "precision/recall/F1 crosschecked with scikit-learn",
                              "accuracy and macro F1 match existing verified metrics", "all input and model checksums unchanged"],
                      sources_sha256=sources)
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT.relative_to(ROOT)}: 28-page PDF, 24 confusion-matrix images/CSVs, four comparison charts, and metric tables.")


if __name__ == "__main__":
    main()
