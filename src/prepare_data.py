"""Оркестрация полного цикла подготовки выборки HaGRID из YAML-конфигурации."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Sequence

import yaml

from src.annotations import ensure_annotations
from src.dataset_config import (
    DEFAULT_DATASET_CONFIG,
    DatasetConfig,
    load_dataset_config,
)
from src.download_dataset import (
    OUTPUT_DIR as LEGACY_IMAGES_DIR,
    count_images_by_class,
    download_samples,
)
from src.manifest import load_manifest
from src.prepare_dataset import (
    CLASSES,
    OUTPUT_PATH as LEGACY_MANIFEST_PATH,
    SAMPLES_PER_CLASS,
    load_annotations,
    save_manifest,
    select_samples,
)
from src.split_dataset import (
    OUTPUT_DIR as LEGACY_SPLITS_DIR,
    save_splits,
    split_dataset,
    validate_splits,
)

RUNS_DIR = Path("data/processed/runs")


def validate_download_result(
    samples: list[dict[str, str]],
    found_by_class: dict[str, int],
    errors: int,
    classes: Sequence[str] = CLASSES,
    samples_per_class: int = SAMPLES_PER_CLASS,
) -> bool:
    """Проверить количество выбранных строк и найденных JPEG по классам.

    Возвращает `True` только при полном manifest, нужном количестве файлов
    каждого класса и отсутствии ошибок загрузки.

    Args:
        samples: строки итогового manifest.
        found_by_class: числа проверенных JPEG по классам.
        errors: число ошибок загрузки.
        classes: классы текущего запуска.
        samples_per_class: требуемое число записей каждого класса.

    Returns:
        `True`, если все записи выборки представлены валидными файлами.
    """
    expected_total = len(classes) * samples_per_class
    return (
        errors == 0
        and len(samples) == expected_total
        and sum(found_by_class.values()) == expected_total
        and all(found_by_class.get(name) == samples_per_class for name in classes)
    )


def _read_previous_manifest(path: Path) -> list[dict[str, str]]:
    """Прочитать предыдущий manifest для сверки повторно используемых JPEG.

    Если файла нет, возвращается пустой список и существующие изображения
    не считаются подтверждёнными.
    """
    if not path.is_file():
        return []
    return load_manifest(path)


def _save_config_snapshot(config: DatasetConfig, path: Path) -> None:
    """Записать нормализованную конфигурацию запуска в YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        yaml.safe_dump(config.as_dict(), output, sort_keys=False, allow_unicode=True)


def prepare_data(config_path: Path = DEFAULT_DATASET_CONFIG) -> int:
    """Выполнить проверку аннотаций, отбор, split и загрузку JPEG.

    Сохраняет конфигурацию и CSV в каталоге запуска. Стандартная конфигурация
    дополнительно обновляет прежние каталоги `data/processed`; пользовательские
    конфигурации используют собственный каталог запуска.

    Args:
        config_path: путь к YAML-настройкам подготовки.

    Returns:
        Код результата: 0 при полной выборке, 1 при неполной загрузке.

    Raises:
        OSError, ValueError, RuntimeError: ошибки файлов, конфигурации,
            аннотаций или невозможность выбрать нужное число записей.
    """
    config = load_dataset_config(config_path)
    run_dir = RUNS_DIR / config.run_id
    is_legacy_default = config == load_dataset_config(DEFAULT_DATASET_CONFIG)

    if is_legacy_default:
        manifest_path = LEGACY_MANIFEST_PATH
        splits_dir = LEGACY_SPLITS_DIR
        images_dir = LEGACY_IMAGES_DIR
    else:
        manifest_path = run_dir / "manifest.csv"
        splits_dir = run_dir / "splits"
        images_dir = run_dir / "images"

    previous_manifest = _read_previous_manifest(manifest_path)
    _save_config_snapshot(config, run_dir / "dataset.yaml")

    print("[1/5] Checking and obtaining official HaGRIDv2 train annotations...")
    ensure_annotations(classes=config.classes, samples_per_class=config.samples_per_class)

    print("[2/5] Validating annotations and selecting samples...")
    data = load_annotations(classes=config.classes)
    samples = select_samples(
        data,
        classes=config.classes,
        samples_per_class=config.samples_per_class,
        seed=config.seed,
    )
    class_counts = Counter(sample["class"] for sample in samples)
    expected_total = len(config.classes) * config.samples_per_class
    if len(samples) != expected_total or any(
        class_counts[name] != config.samples_per_class for name in config.classes
    ):
        raise RuntimeError("Selected manifest does not match the dataset config.")

    save_manifest(samples, run_dir / "manifest.csv")
    if is_legacy_default:
        save_manifest(samples, manifest_path)

    print("[3/5] Creating train, validation, and test CSV files...")
    splits = split_dataset(samples, config.split, config.seed)
    validate_splits(splits)
    save_splits(splits, run_dir / "splits")
    if is_legacy_default:
        save_splits(splits, splits_dir)
    split_counts = {name: len(rows) for name, rows in splits.items()}
    if sum(split_counts.values()) != len(samples):
        raise RuntimeError(f"Split size mismatch: {split_counts}")

    print("[4/5] Downloading selected images using HTTP Range requests...")
    download_counts = download_samples(
        samples,
        output_dir=images_dir,
        reusable_manifest=previous_manifest,
    )

    print("[5/5] Checking the downloaded dataset...")
    found_by_class = count_images_by_class(samples, images_dir)
    found_total = sum(found_by_class.values())
    errors = download_counts["failed"]
    complete = validate_download_result(
        samples,
        found_by_class,
        errors,
        config.classes,
        config.samples_per_class,
    )

    print("\nHaGRID preparation summary")
    print(f"Run ID: {config.run_id}")
    print(f"Run files: {run_dir}")
    print(f"Manifest records: {len(samples)}")
    print(f"Train / validation / test: {split_counts}")
    print(f"Downloaded: {download_counts['downloaded']}")
    print(f"Already present: {download_counts['skipped']}")
    print(f"Download errors: {errors}")
    image_bytes = download_counts["downloaded_bytes"] + download_counts["skipped_bytes"]
    print(f"Selected JPEG data: {image_bytes:,} bytes ({image_bytes / (1024 ** 2):.1f} MiB)")
    print(f"Found valid JPEGs: {found_total}/{len(samples)}")
    print(f"Valid JPEGs by class: {found_by_class}")
    print(f"Status: {'SUCCESS' if complete else 'INCOMPLETE'}")
    return 0 if complete else 1


def main(argv: Sequence[str] | None = None) -> None:
    """Разобрать `--config`, запустить подготовку и завершить с её кодом.

    `argv` позволяет передать аргументы напрямую при программном вызове;
    без него используются аргументы командной строки.
    """
    parser = argparse.ArgumentParser(description="Prepare a configured HaGRID subset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DATASET_CONFIG,
        help=f"Dataset YAML configuration (default: {DEFAULT_DATASET_CONFIG})",
    )
    args = parser.parse_args(argv)
    try:
        raise SystemExit(prepare_data(args.config))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Data preparation failed: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
