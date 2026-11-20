
"""Разбиение manifest HaGRID на train, validation и test."""

import csv
import random
from collections import Counter
from pathlib import Path

if __package__:
    from src.manifest import load_manifest
else:  # Support direct execution with python src/split_dataset.py.
    from manifest import load_manifest


MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_DIR = Path("data/processed/splits")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SPLIT_NAMES = ("train", "validation", "test")


def split_class_samples(
    samples: list[dict[str, str]],
    rng: random.Random,
) -> dict[str, list[dict[str, str]]]:
    """Перемешать записи одного класса и разделить по заданным долям."""
    shuffled = samples.copy()
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def split_dataset(
    samples: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """Разделить записи по классам с фиксированным seed.

    Перемешиваются изображения отдельно внутри класса, а не группы
    пользователей. Возвращает словарь с ключами train/validation/test.
    """
    rng = random.Random(SEED)
    samples_by_class: dict[str, list[dict[str, str]]] = {}

    for sample in samples:
        samples_by_class.setdefault(sample["class"], []).append(sample)

    splits = {name: [] for name in SPLIT_NAMES}

    for class_name in sorted(samples_by_class):
        class_splits = split_class_samples(samples_by_class[class_name], rng)

        for split_name in SPLIT_NAMES:
            splits[split_name].extend(class_splits[split_name])

    return splits


def validate_splits(
    splits: dict[str, list[dict[str, str]]],
) -> None:
    """Проверить уникальность image ID и отсутствие утечки user ID.

    Raises:
        ValueError: если пользователь или изображение встречается более чем
            в одной выборке.
    """
    user_sets = {
        name: {sample["user_id"] for sample in samples}
        for name, samples in splits.items()
    }

    for first_index, first_name in enumerate(SPLIT_NAMES):
        for second_name in SPLIT_NAMES[first_index + 1:]:
            overlap = user_sets[first_name] & user_sets[second_name]
            if overlap:
                raise ValueError(
                    f"User leakage between {first_name} and {second_name}: "
                    f"{len(overlap)} overlapping users"
                )

    all_ids = [
        sample["image_id"]
        for samples in splits.values()
        for sample in samples
    ]

    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate image IDs found across splits")


def save_splits(
    splits: dict[str, list[dict[str, str]]],
) -> None:
    """Записать CSV-файлы split в `OUTPUT_DIR`."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "class", "user_id"]

    for split_name, samples in splits.items():
        output_path = OUTPUT_DIR / f"{split_name}.csv"

        with output_path.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(samples)


def print_statistics(
    splits: dict[str, list[dict[str, str]]],
) -> None:
    """Напечатать размеры выборок и распределения классов."""
    print(f"Random seed: {SEED}")
    print(f"Total samples: {sum(map(len, splits.values()))}")
    print()

    for split_name, samples in splits.items():
        counts = Counter(sample["class"] for sample in samples)

        print(f"{split_name}: {len(samples)} images")
        for class_name in sorted(counts):
            print(f"  {class_name}: {counts[class_name]}")
        print()


def main() -> None:
    """Прочитать manifest, разделить, проверить и сохранить CSV выборок."""
    samples = load_manifest(MANIFEST_PATH)
    splits = split_dataset(samples)

    validate_splits(splits)
    save_splits(splits)
    print_statistics(splits)

    print(f"Split manifests saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
