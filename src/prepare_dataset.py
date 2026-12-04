"""Отбор сбалансированного manifest из аннотаций HaGRID train."""

import csv
import json
import random
from pathlib import Path


ANNOTATIONS_DIR = Path("data/raw/annotations/train")
OUTPUT_PATH = Path("data/processed/manifest.csv")

CLASSES = [
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "ok",
    "one",
    "palm",
    "peace",
    "stop",
]
DEFAULT_CLASSES = tuple(CLASSES)

SAMPLES_PER_CLASS = 500
SEED = 42


def load_annotations(
    annotations_dir: Path = ANNOTATIONS_DIR,
    classes: tuple[str, ...] = DEFAULT_CLASSES,
):
    """Прочитать JSON выбранных классов и оставить поля отбора.

    Для каждого класса читает `<annotations_dir>/<class>.json` и формирует
    список записей с `image_id`, `class` и `user_id`.

    Args:
        annotations_dir: каталог train JSON.
        classes: классы, которые следует прочитать.

    Returns:
        Словарь, где ключ – имя класса, значение – список записей.

    Raises:
        ValueError: JSON отсутствует, повреждён или не содержит нужную структуру.
    """
    data = {}

    for class_name in classes:
        path = annotations_dir / f"{class_name}.json"

        try:
            with path.open("r", encoding="utf-8") as file:
                annotations = json.load(file)
        except FileNotFoundError as error:
            raise ValueError(f"Missing annotation file: {path}") from error
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}: {error}") from error
        if not isinstance(annotations, dict):
            raise ValueError(f"Annotations in {path} must be a JSON object.")

        data[class_name] = []
        for image_id, annotation in annotations.items():
            if not isinstance(annotation, dict):
                raise ValueError(f"Annotation '{image_id}' in {path} must be an object.")
            user_id = annotation.get("user_id")
            if not isinstance(user_id, str) or not user_id.strip():
                raise ValueError(
                    f"Annotation '{image_id}' in {path} has no valid user_id."
                )
            data[class_name].append(
                {"image_id": image_id, "class": class_name, "user_id": user_id}
            )

    return data


def select_samples(
    data,
    classes: tuple[str, ...] = DEFAULT_CLASSES,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = SEED,
):
    """Воспроизводимо выбрать заданное число изображений каждого класса.

    Кандидаты каждого класса перемешиваются локальным генератором с заданным
    `seed`. Пользователь исключается глобально для всех классов.

    Args:
        data: записи, подготовленные `load_annotations`.
        classes: порядок классов отбора.
        samples_per_class: требуемое число изображений каждого класса.
        seed: seed генератора случайных чисел.

    Returns:
        Список выбранных записей с уникальными `user_id`.

    Raises:
        RuntimeError: если с учётом уже выбранных пользователей не набирается
            нужное число записей для очередного класса.
    """
    rng = random.Random(seed)

    selected = []
    used_users = set()

    for class_name in classes:
        candidates = data[class_name].copy()
        rng.shuffle(candidates)

        class_selected = []

        for item in candidates:
            if item["user_id"] in used_users:
                continue

            class_selected.append(item)
            used_users.add(item["user_id"])

            if len(class_selected) == samples_per_class:
                break

        if len(class_selected) < samples_per_class:
            raise RuntimeError(
                f"Could not select {samples_per_class} samples "
                f"for class '{class_name}'. "
                f"Selected: {len(class_selected)}."
            )

        selected.extend(class_selected)

    return selected


def save_manifest(samples, output_path: Path = OUTPUT_PATH):
    """Сохранить записи manifest в CSV с фиксированными столбцами.

    Создаёт родительский каталог при необходимости и перезаписывает файл.

    Args:
        samples: строки с `image_id`, `class` и `user_id`.
        output_path: путь создаваемого CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_id", "class", "user_id"],
        )

        writer.writeheader()
        writer.writerows(samples)


def main():
    """Запустить стандартный отбор из train-аннотаций и сохранить manifest."""
    data = load_annotations()
    samples = select_samples(data)
    save_manifest(samples)

    print(f"Selected samples: {len(samples)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")
    print(f"Unique users: {len({item['user_id'] for item in samples})}")
    print(f"Manifest: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
