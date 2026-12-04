from __future__ import annotations

import pytest

from src.dataset_config import DEFAULT_DATASET_CONFIG, load_dataset_config


def write_config(tmp_path, content: str):
    path = tmp_path / "dataset.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_default_config_contains_current_dataset_settings():
    config = load_dataset_config(DEFAULT_DATASET_CONFIG)
    assert config.classes == (
        "call", "dislike", "fist", "four", "like", "ok", "one", "palm", "peace", "stop"
    )
    assert config.samples_per_class == 500
    assert config.seed == 42
    assert config.split == {"train": 0.7, "validation": 0.15, "test": 0.15}


def test_custom_config_allows_supported_subset_and_size(tmp_path):
    config_path = write_config(
        tmp_path,
        """classes: [palm, stop]
samples_per_class: 200
seed: 7
split: {train: 0.5, validation: 0.25, test: 0.25}
""",
    )
    config = load_dataset_config(config_path)
    assert config.classes == ("palm", "stop")
    assert config.samples_per_class == 200
    assert config.run_id == load_dataset_config(config_path).run_id


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        ("classes: [unknown]\nsamples_per_class: 1\nseed: 0\nsplit: {train: 1, validation: 0, test: 0}\n", "Unsupported classes"),
        ("classes: [palm, palm]\nsamples_per_class: 1\nseed: 0\nsplit: {train: 1, validation: 0, test: 0}\n", "Duplicate classes"),
        ("classes: [palm]\nsamples_per_class: 0\nseed: 0\nsplit: {train: 1, validation: 0, test: 0}\n", "at least 1"),
        ("classes: [palm]\nsamples_per_class: 1\nseed: 0\nsplit: {train: 0.8, validation: 0.1, test: 0.2}\n", "sum to 1"),
        ("classes: [palm]\nsamples_per_class: 1\nseed: 0\nsplit: {train: 1, validation: 0, test: 0}\nextra: true\n", "unknown keys"),
    ],
)
def test_invalid_dataset_configuration_has_clear_error(tmp_path, config_text, message):
    with pytest.raises(ValueError, match=message):
        load_dataset_config(write_config(tmp_path, config_text))


def test_malformed_yaml_has_clear_error(tmp_path):
    with pytest.raises(ValueError, match="Could not read dataset config"):
        load_dataset_config(write_config(tmp_path, "classes: [palm\n"))
