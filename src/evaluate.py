"""Evaluate the trained gesture classification model on the test dataset."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.model import build_model, load_checkpoint
from src.train import GestureDataset, select_device


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a saved model and export test metrics."""
    dataset_config = config["dataset"]
    training_config = config["training"]
    classes = dataset_config["classes"]

    device = select_device()
    print(f"Device: {device.type}")

    test_dataset = GestureDataset(
        Path(dataset_config["manifest_dir"]) / "test.csv",
        dataset_config["images_dir"],
        classes,
        config["model"]["input_size"],
        augment=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=training_config["num_workers"],
        pin_memory=False,
    )

    model = build_model(config).to(device)
    model = load_checkpoint(
        model,
        config["checkpoint"]["path"],
        device=device,
    )
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        average=None,
        zero_division=0,
    )

    averages = {}
    for average in ("macro", "weighted", "micro"):
        p, r, f, _ = precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=list(range(len(classes))),
            average=average,
            zero_division=0,
        )
        averages[average] = {
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(f),
        }

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model": config["model"]["name"],
        "checkpoint": config["checkpoint"]["path"],
        "test_samples": len(test_dataset),
        "accuracy": float(accuracy),
        "averages": averages,
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(report[class_name]["support"]),
            }
            for index, class_name in enumerate(classes)
        },
    }

    with (results_dir / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    with (results_dir / "test_classification_report.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1_score",
            "support",
        ])

        for class_name in classes:
            row = metrics["per_class"][class_name]
            writer.writerow([
                class_name,
                row["precision"],
                row["recall"],
                row["f1_score"],
                row["support"],
            ])

        for average, values in averages.items():
            writer.writerow([
                f"{average}_avg",
                values["precision"],
                values["recall"],
                values["f1_score"],
                "",
            ])

    with (results_dir / "test_confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])

        for class_name, row in zip(classes, matrix):
            writer.writerow([class_name, *row.tolist()])

    print("\nTest results")
    print(f"Samples: {len(test_dataset)}")
    print(f"Accuracy: {accuracy:.4f}")

    for average, values in averages.items():
        print(
            f"{average.capitalize()} — "
            f"Precision: {values['precision']:.4f}, "
            f"Recall: {values['recall']:.4f}, "
            f"F1: {values['f1_score']:.4f}"
        )

    print("\nPer-class metrics:")
    for class_name, values in metrics["per_class"].items():
        print(
            f"{class_name}: "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}, "
            f"F1={values['f1_score']:.4f}"
        )

    print("\nConfusion matrix:")
    print(matrix)

    print("\nSaved:")
    print("results/test_metrics.json")
    print("results/test_classification_report.csv")
    print("results/test_confusion_matrix.csv")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the gesture classification model."
    )
    parser.add_argument(
        "--config",
        default="configs/best_config.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    evaluate(config)


if __name__ == "__main__":
    main()