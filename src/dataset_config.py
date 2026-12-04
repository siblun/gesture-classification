"""Чтение и строгая проверка YAML-настроек подготовки HaGRID."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.hagrid_config import ARCHIVE_URLS

DEFAULT_DATASET_CONFIG = Path("configs/dataset.yaml")
CONFIG_KEYS = {"classes", "samples_per_class", "seed", "split"}
SPLIT_KEYS = ("train", "validation", "test")


@dataclass(frozen=True)
class DatasetConfig:
    """Проверенные параметры одной подготовки выборки.

    `classes` сохраняет заданный порядок, а `split` содержит доли
    train/validation/test, сумма которых равна единице.
    """

    classes: tuple[str, ...]
    samples_per_class: int
    seed: int
    split: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        """Вернуть конфигурацию в сериализуемом виде для YAML-снимка."""
        return {
            "classes": list(self.classes),
            "samples_per_class": self.samples_per_class,
            "seed": self.seed,
            "split": dict(self.split),
        }

    @property
    def run_id(self) -> str:
        """Короткий стабильный SHA-256 идентификатор содержимого конфигурации."""
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_dataset_config(path: Path = DEFAULT_DATASET_CONFIG) -> DatasetConfig:
    """Прочитать YAML и вернуть конфигурацию после проверки всех полей.

    Проверяет классы по карте архивов, тип и диапазон количества изображений,
    целочисленный seed, точный набор split-ключей и сумму долей.

    Args:
        path: путь к YAML; по умолчанию используется `configs/dataset.yaml`.

    Returns:
        Экземпляр `DatasetConfig` с нормализованными долями.

    Raises:
        ValueError: файл не читается, YAML повреждён или параметры невалидны.
    """
    try:
        with path.open("r", encoding="utf-8") as source:
            raw = yaml.safe_load(source)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read dataset config '{path}': {error}") from error

    if not isinstance(raw, dict):
        raise ValueError("Dataset config must be a YAML mapping.")
    unknown = set(raw) - CONFIG_KEYS
    missing = CONFIG_KEYS - set(raw)
    if unknown or missing:
        details = []
        if unknown:
            details.append(f"unknown keys: {', '.join(sorted(map(str, unknown)))}")
        if missing:
            details.append(f"missing keys: {', '.join(sorted(missing))}")
        raise ValueError("Invalid dataset config (" + "; ".join(details) + ").")

    classes = raw["classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError("'classes' must be a non-empty list.")
    if any(not isinstance(name, str) for name in classes):
        raise ValueError("Every class name must be a string.")
    class_names = [name for name in classes if isinstance(name, str)]
    duplicates = sorted({name for name in class_names if class_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate classes: {', '.join(duplicates)}.")
    unsupported = [name for name in classes if name not in ARCHIVE_URLS]
    if unsupported:
        raise ValueError(
            f"Unsupported classes: {', '.join(unsupported)}. "
            f"Supported classes: {', '.join(ARCHIVE_URLS)}."
        )

    samples_per_class = raw["samples_per_class"]
    if isinstance(samples_per_class, bool) or not isinstance(samples_per_class, int):
        raise ValueError("'samples_per_class' must be an integer greater than or equal to 1.")
    if samples_per_class < 1:
        raise ValueError("'samples_per_class' must be at least 1.")

    seed = raw["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("'seed' must be an integer.")

    split = raw["split"]
    if not isinstance(split, dict):
        raise ValueError("'split' must be a mapping with train, validation, and test.")
    unknown_split = set(split) - set(SPLIT_KEYS)
    missing_split = set(SPLIT_KEYS) - set(split)
    if unknown_split or missing_split:
        details = []
        if unknown_split:
            details.append(
                f"unknown split keys: {', '.join(sorted(map(str, unknown_split)))}"
            )
        if missing_split:
            details.append(
                f"missing split keys: {', '.join(sorted(map(str, missing_split)))}"
            )
        raise ValueError("Invalid 'split' config (" + "; ".join(details) + ").")
    split_values: dict[str, float] = {}
    for name in SPLIT_KEYS:
        value = split[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Split proportion '{name}' must be a number.")
        if value < 0 or value > 1 or not math.isfinite(value):
            raise ValueError(f"Split proportion '{name}' must be between 0 and 1.")
        split_values[name] = float(value)
    if not math.isclose(sum(split_values.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Split proportions for train, validation, and test must sum to 1.")

    return DatasetConfig(tuple(classes), samples_per_class, seed, split_values)
