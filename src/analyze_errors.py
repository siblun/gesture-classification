"""Анализ ошибок модели на test и экспорт визуальных примеров."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from src.dataset import GestureDataset
from src.model import load_config, load_trained_model
from src.train import select_device


def analyze_errors(config: dict[str, Any]) -> None:
    """Найти ошибки модели и сохранить сводки и контактные листы.

    `config` должен содержать секции dataset, model, training и checkpoint.
    Читает `test.csv` и изображения из конфигурации; создаёт CSV, PNG и JPEG
    в `results/error_analysis/`. Функция ничего не возвращает.

    Args:
        config: параметры модели, checkpoint и тестовых данных.

    Побочные эффекты:
        Выполняет inference, печатает сводку и создаёт таблицы и изображения
        в `results/error_analysis/`.

    Raises:
        OSError, FileNotFoundError: checkpoint, test CSV или изображение недоступны.
    """
    dataset_config = config["dataset"]
    training_config = config["training"]
    classes = dataset_config["classes"]
    images_dir = Path(dataset_config["images_dir"])
    test_csv = Path(dataset_config["manifest_dir"]) / "test.csv"

    output_dir = Path("results/error_analysis")
    examples_dir = output_dir / "misclassified"
    examples_dir.mkdir(parents=True, exist_ok=True)

    dataset = GestureDataset(
        test_csv,
        images_dir,
        classes,
        config["model"]["input_size"],
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=training_config["num_workers"],
    )

    device = select_device()
    print(f"Device: {device.type}")

    model = load_trained_model(config, device)

    errors = []
    pair_counts = Counter()
    confusion_counts = Counter()

    sample_index = 0
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().tolist()

            for true_index, predicted_index in zip(
                labels.tolist(), predictions
            ):
                sample = dataset.samples[sample_index]
                sample_index += 1

                if true_index == predicted_index:
                    continue

                true_class = classes[true_index]
                predicted_class = classes[predicted_index]
                image_id = sample["image_id"]
                user_id = sample["user_id"]

                source_path = (
                    images_dir / true_class / f"{image_id}.jpg"
                )
                pair_name = f"{true_class}_to_{predicted_class}"
                pair_dir = examples_dir / pair_name
                pair_dir.mkdir(parents=True, exist_ok=True)

                destination = pair_dir / f"{image_id}.jpg"
                with Image.open(source_path) as image:
                    image.convert("RGB").save(destination)

                errors.append({
                    "image_id": image_id,
                    "user_id": user_id,
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "image_path": str(destination),
                })
                pair_counts[pair_name] += 1
                confusion_counts[(true_class, predicted_class)] += 1

    # Сохранить строки всех ошибочно классифицированных образцов.
    csv_path = output_dir / "misclassified_samples.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "image_id",
            "user_id",
            "true_class",
            "predicted_class",
            "image_path",
        ])
        writer.writeheader()
        writer.writerows(errors)

    # Сохранить пары истинного и предсказанного классов по частоте.
    pairs_path = output_dir / "confusion_pairs.csv"
    with pairs_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true_class", "predicted_class", "count"])
        for (true_class, predicted_class), count in (
            confusion_counts.most_common()
        ):
            writer.writerow([true_class, predicted_class, count])

    # Построить график для десяти наиболее частых пар ошибок.
    top_pairs = confusion_counts.most_common(10)
    if top_pairs:
        labels = [
            f"{true} → {predicted}"
            for (true, predicted), _ in top_pairs
        ]
        values = [count for _, count in top_pairs]

        plt.figure(figsize=(10, 6))
        plt.barh(labels[::-1], values[::-1])
        plt.xlabel("Number of errors")
        plt.title("Most frequent classification errors")
        plt.tight_layout()
        plt.savefig(output_dir / "top_confusion_pairs.png", dpi=200)
        plt.close()

    # Создать контактные листы для наиболее частых пар ошибок.
    for (true_class, predicted_class), _ in top_pairs:
        pair_name = f"{true_class}_to_{predicted_class}"
        pair_dir = examples_dir / pair_name
        image_paths = sorted(pair_dir.glob("*.jpg"))

        if not image_paths:
            continue

        thumb_size = (160, 160)
        columns = 4
        rows = (len(image_paths) + columns - 1) // columns
        sheet = Image.new(
            "RGB",
            (columns * 220, rows * 205),
            "white",
        )
        draw = ImageDraw.Draw(sheet)

        for index, image_path in enumerate(image_paths):
            with Image.open(image_path) as image:
                image.thumbnail(thumb_size)
                x = (index % columns) * 220
                y = (index // columns) * 205
                sheet.paste(image, (x, y))
                draw.text(
                    (x, y + 165),
                    f"{true_class} → {predicted_class}",
                    fill="black",
                )

        sheet.save(pair_dir / "contact_sheet.jpg", quality=90)

    print(f"\nTest samples: {len(dataset)}")
    print(f"Misclassified samples: {len(errors)}")
    print(f"Error rate: {len(errors) / len(dataset):.2%}")
    print("\nMost frequent confusion pairs:")
    for (true_class, predicted_class), count in top_pairs:
        print(f"{true_class} → {predicted_class}: {count}")

    print(f"\nResults saved to: {output_dir}")


def main() -> None:
    """Прочитать `--config` и запустить анализ на тестовой выборке."""
    parser = argparse.ArgumentParser(
        description="Analyze model errors on the test dataset."
    )
    parser.add_argument(
        "--config",
        default="configs/best_config.yaml",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))

    analyze_errors(config)


if __name__ == "__main__":
    main()
