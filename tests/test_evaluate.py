"""Tests for evaluation metrics and result exports."""

import csv
import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.evaluate import calculate_metrics, export_results


def _calculate(all_labels, all_predictions, classes):
    return calculate_metrics(
        all_labels,
        all_predictions,
        classes,
        "efficientnet_b0",
        "checkpoints/model.pth",
        len(all_labels),
    )


def test_calculate_metrics_values():
    classes = ["stop", "call", "peace"]
    labels = [0, 0, 1, 1, 1, 2]
    predictions = [0, 1, 1, 1, 0, 2]

    metrics, matrix = _calculate(labels, predictions, classes)

    assert metrics["accuracy"] == 4 / 6
    assert metrics["averages"].keys() == {"macro", "weighted", "micro"}
    assert metrics["per_class"]["stop"]["support"] == 2
    assert metrics["per_class"]["call"]["support"] == 3
    assert metrics["per_class"]["peace"]["support"] == 1
    np.testing.assert_array_equal(
        matrix,
        np.array([[1, 1, 0], [1, 2, 0], [0, 0, 1]]),
    )


def test_calculate_metrics_preserves_class_order():
    classes = ["zebra", "apple", "mango"]
    metrics, matrix = _calculate([0, 1, 2], [0, 2, 1], classes)

    assert list(metrics["per_class"]) == classes
    assert metrics["per_class"]["zebra"]["support"] == 1
    np.testing.assert_array_equal(
        matrix,
        np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]),
    )


def test_calculate_metrics_support_for_class_without_examples():
    metrics, matrix = _calculate([0, 0, 1], [0, 1, 1], ["one", "two", "three"])

    assert metrics["per_class"]["three"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "support": 0,
    }
    assert matrix.shape == (3, 3)
    assert matrix[2].tolist() == [0, 0, 0]


def test_export_results_writes_json_and_csv(tmp_path):
    classes = ["stop", "call", "peace"]
    metrics, matrix = _calculate([0, 1, 1], [0, 0, 1], classes)

    export_results(metrics, matrix, classes, tmp_path)

    with (tmp_path / "test_metrics.json").open(encoding="utf-8") as file:
        saved_metrics = json.load(file)
    assert saved_metrics == metrics

    with (tmp_path / "test_classification_report.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        report_rows = list(csv.reader(file))
    assert report_rows[0] == [
        "class", "precision", "recall", "f1_score", "support"
    ]
    assert [row[0] for row in report_rows[1:]] == [
        "stop", "call", "peace", "macro_avg", "weighted_avg", "micro_avg"
    ]
    assert [row[-1] for row in report_rows[-3:]] == ["", "", ""]

    with (tmp_path / "test_confusion_matrix.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        matrix_rows = list(csv.reader(file))
    assert matrix_rows == [
        ["true/predicted", *classes],
        ["stop", "1", "0", "0"],
        ["call", "1", "1", "0"],
        ["peace", "0", "0", "0"],
    ]


def test_results_match_previous_metric_calculation():
    classes = ["stop", "call", "peace", "other"]
    labels = [0, 0, 1, 1, 1, 2]
    predictions = [0, 1, 1, 2, 0, 2]
    metrics, matrix = _calculate(labels, predictions, classes)
    class_labels = list(range(len(classes)))

    old_accuracy = accuracy_score(labels, predictions)
    old_precision, old_recall, old_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=class_labels,
        average=None,
        zero_division=0,
    )
    old_averages = {}
    for average in ("macro", "weighted", "micro"):
        p, r, f, _ = precision_recall_fscore_support(
            labels,
            predictions,
            labels=class_labels,
            average=average,
            zero_division=0,
        )
        old_averages[average] = {
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(f),
        }
    old_report = classification_report(
        labels,
        predictions,
        labels=class_labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    old_per_class = {
        class_name: {
            "precision": float(old_precision[index]),
            "recall": float(old_recall[index]),
            "f1_score": float(old_f1[index]),
            "support": int(old_report[class_name]["support"]),
        }
        for index, class_name in enumerate(classes)
    }

    assert metrics["accuracy"] == float(old_accuracy)
    assert metrics["averages"] == old_averages
    assert metrics["per_class"] == old_per_class
    np.testing.assert_array_equal(
        matrix,
        confusion_matrix(labels, predictions, labels=class_labels),
    )
