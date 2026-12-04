"""Сводная статистика исходных JSON-аннотаций HaGRID по классам."""

import json
from collections import defaultdict
from pathlib import Path


ANNOTATIONS_DIR = Path("data/raw/annotations")
SPLITS = ("train", "val", "test")


def load_annotation_file(path: Path) -> dict:
    """Прочитать JSON-файл аннотаций.

    Args:
        path: путь к файлу одного класса.

    Returns:
        Объект аннотаций, индексированный `image_id`.

    Raises:
        OSError: файл недоступен.
        json.JSONDecodeError: содержимое не является корректным JSON.
    """
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def analyze_dataset() -> None:
    """Подсчитать изображения и уникальных пользователей по split и классу.

    Читает JSON-файлы из `data/raw/annotations/{train,val,test}` и печатает
    таблицу в stdout; файлы проекта не создаёт.

    Raises:
        KeyError: запись не содержит `labels` или `user_id`.
        OSError, json.JSONDecodeError: файл аннотаций нельзя прочитать.
    """
    statistics = defaultdict(
        lambda: {
            "train": 0,
            "val": 0,
            "test": 0,
            "users": set(),
        }
    )

    for split in SPLITS:
        split_dir = ANNOTATIONS_DIR / split

        for annotation_file in sorted(split_dir.glob("*.json")):
            annotations = load_annotation_file(annotation_file)

            for annotation in annotations.values():
                labels = annotation["labels"]
                user_id = annotation["user_id"]

                for label in labels:
                    statistics[label][split] += 1
                    statistics[label]["users"].add(user_id)

    print(
        f"{'Class':<20}"
        f"{'Train':>10}"
        f"{'Val':>10}"
        f"{'Test':>10}"
        f"{'Total':>10}"
        f"{'Users':>10}"
    )

    print("-" * 70)

    for label in sorted(statistics):
        train = statistics[label]["train"]
        val = statistics[label]["val"]
        test = statistics[label]["test"]
        total = train + val + test
        users = len(statistics[label]["users"])

        print(
            f"{label:<20}"
            f"{train:>10}"
            f"{val:>10}"
            f"{test:>10}"
            f"{total:>10}"
            f"{users:>10}"
        )


def main() -> None:
    """Запустить анализ исходных JSON-аннотаций HaGRID."""
    analyze_dataset()


if __name__ == "__main__":
    main()
