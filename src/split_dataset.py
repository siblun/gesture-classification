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
    split_ratios: dict[str, float] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Перемешать записи одного класса и распределить по трём частям.

    При дробных размерах остаточные записи назначаются частям по наибольшей
    дробной доле, чтобы сумма размеров совпала с исходным количеством.

    Args:
        samples: строки одного класса.
        rng: генератор, общий для воспроизводимого разбиения.
        split_ratios: доли train/validation/test; по умолчанию константы модуля.

    Returns:
        Словарь со списками `train`, `validation`, `test`.
    """
    ratios = split_ratios or {
        "train": TRAIN_RATIO,
        "validation": VAL_RATIO,
        "test": TEST_RATIO,
    }
    shuffled = samples.copy()
    rng.shuffle(shuffled)

    total = len(shuffled)
    exact_counts = {name: total * ratios[name] for name in SPLIT_NAMES}
    counts = {name: int(exact_counts[name]) for name in SPLIT_NAMES}
    remainder = total - sum(counts.values())
    by_fraction = sorted(
        SPLIT_NAMES,
        key=lambda name: exact_counts[name] - counts[name],
        reverse=True,
    )
    for name in by_fraction[:remainder]:
        counts[name] += 1

    boundaries = (counts["train"], counts["train"] + counts["validation"])
    return {
        "train": shuffled[:boundaries[0]],
        "validation": shuffled[boundaries[0]:boundaries[1]],
        "test": shuffled[boundaries[1]:],
    }


def split_dataset(
    samples: list[dict[str, str]],
    split_ratios: dict[str, float] | None = None,
    seed: int = SEED,
) -> dict[str, list[dict[str, str]]]:
    """Разделить manifest отдельно внутри каждого класса.

    Функция распределяет изображения, а не группы пользователей. Seed и доли
    можно задать при вызове; при пропуске используются значения по умолчанию.

    Args:
        samples: полный список строк manifest.
        split_ratios: доли трёх частей, сумма которых должна равняться 1.
        seed: seed перемешивания.

    Returns:
        Словарь со списками строк для каждого split.
    """
    rng = random.Random(seed)
    samples_by_class: dict[str, list[dict[str, str]]] = {}

    for sample in samples:
        samples_by_class.setdefault(sample["class"], []).append(sample)

    splits = {name: [] for name in SPLIT_NAMES}

    for class_name in sorted(samples_by_class):
        class_splits = split_class_samples(samples_by_class[class_name], rng, split_ratios)

        for split_name in SPLIT_NAMES:
            splits[split_name].extend(class_splits[split_name])

    return splits


def validate_splits(
    splits: dict[str, list[dict[str, str]]],
) -> None:
    """Проверить межсплитовые пересечения пользователей и идентификаторов.

    Повторы `user_id` внутри одного split не проверяются; проверяется только
    их пересечение между разными частями. `image_id` должен быть уникален
    во всём наборе.

    Args:
        splits: словарь CSV-строк по именам частей.

    Raises:
        ValueError: обнаружено пересечение `user_id` между частями или повтор
            `image_id`.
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
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Записать по CSV-файлу для каждого split.

    Создаёт каталог вывода при необходимости и перезаписывает существующие
    файлы с колонками `image_id`, `class`, `user_id`.

    Args:
        splits: словарь списков строк по именам частей.
        output_dir: каталог файлов `train.csv`, `validation.csv`, `test.csv`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "class", "user_id"]

    for split_name, samples in splits.items():
        output_path = output_dir / f"{split_name}.csv"

        with output_path.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(samples)


def print_statistics(
    splits: dict[str, list[dict[str, str]]],
) -> None:
    """Напечатать размеры split и число записей каждого класса."""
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
    """Запустить стандартное разбиение manifest, проверки и запись CSV."""
    samples = load_manifest(MANIFEST_PATH)
    splits = split_dataset(samples)

    validate_splits(splits)
    save_splits(splits)
    print_statistics(splits)

    print(f"Split manifests saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
