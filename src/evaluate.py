"""Расчёт метрик модели на test и экспорт результатов оценки."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.dataset import GestureDataset
from src.model import load_config, load_trained_model
from src.train import select_device


def calculate_metrics(
    all_labels: list[int],
    all_predictions: list[int],
    classes: list[str],
    model_name: str,
    checkpoint: str,
    test_samples: int,
) -> tuple[dict[str, Any], Any]:
    """Рассчитать accuracy, per-class/average метрики и confusion matrix.

    Классы и соответствующие индексы задаются порядком `classes`.
    Возвращает словарь метрик прежней JSON-структуры и матрицу ошибок.
    Функция не читает и не записывает файлы.

    Args:
        all_labels: истинные индексы классов.
        all_predictions: предсказанные индексы классов.
        classes: имена классов в порядке индексов.
        model_name: имя модели для результата.
        checkpoint: путь использованного checkpoint.
        test_samples: число оценённых изображений.

    Returns:
        Пара из словаря метрик и матрицы ошибок sklearn.
    """
    labels = list(range(len(classes)))
    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )

    averages = {}
    for average in ("macro", "weighted", "micro"):
        p, r, f, _ = precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=labels,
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
        labels=labels,
    )

    metrics = {
        "model": model_name,
        "checkpoint": checkpoint,
        "test_samples": test_samples,
        "accuracy": float(accuracy),
        "averages": averages,
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(support[index]),
            }
            for index, class_name in enumerate(classes)
        },
    }
    return metrics, matrix


def export_results(
    metrics: dict[str, Any],
    matrix: Any,
    classes: list[str],
    results_dir: str | Path = "results",
) -> None:
    """Сохранить метрики и confusion matrix в JSON и CSV.

    Создаёт каталог `results_dir` и файлы `test_metrics.json`,
    `test_classification_report.csv`, `test_confusion_matrix.csv`.

    Args:
        metrics: итоговый словарь метрик.
        matrix: матрица ошибок в порядке `classes`.
        classes: подписи классов.
        results_dir: каталог файлов результата.

    Raises:
        OSError: каталог или файлы результата недоступны для записи.
    """
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    with (results_path / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    averages = metrics["averages"]
    with (results_path / "test_classification_report.csv").open(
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

    with (results_path / "test_confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])

        for class_name, row in zip(classes, matrix):
            writer.writerow([class_name, *row.tolist()])


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """Оценить checkpoint на test, экспортировать и вернуть метрики.

    Читает `test.csv` и изображения из секции dataset, загружает checkpoint
    из конфигурации. Создаёт три файла результатов в `results/`.

    Args:
        config: настройки модели, checkpoint, test-данных и DataLoader.

    Returns:
        Рассчитанные метрики.

    Побочные эффекты:
        Печатает сводку и создаёт файлы оценки в `results/`.

    Raises:
        OSError, FileNotFoundError, ValueError: отсутствуют или некорректны
            manifest, изображения либо checkpoint.
    """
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

    model = load_trained_model(config, device)

    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())

    metrics, matrix = calculate_metrics(
        all_labels,
        all_predictions,
        classes,
        config["model"]["name"],
        config["checkpoint"]["path"],
        len(test_dataset),
    )

    export_results(metrics, matrix, classes)

    print("\nTest results")
    print(f"Samples: {len(test_dataset)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")

    for average, values in metrics["averages"].items():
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
    """Прочитать `--config`, загрузить настройки и выполнить оценку."""
    parser = argparse.ArgumentParser(
        description="Evaluate the gesture classification model."
    )
    parser.add_argument(
        "--config",
        default="configs/best_config.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))

    evaluate(config)


if __name__ == "__main__":
    main()
