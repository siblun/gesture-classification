
"""Tests for the gesture classification training pipeline."""

import csv

import pytest
import torch
from PIL import Image

from src.train import (
    GestureDataset,
    create_dataloaders,
    run_epoch,
    save_history,
)


def test_gesture_dataset_loads_image(tmp_path):
    images_dir = tmp_path / "images"
    class_dir = images_dir / "call"
    class_dir.mkdir(parents=True)

    Image.new("RGB", (32, 32), color="white").save(
        class_dir / "sample-1.jpg"
    )

    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "image_id,class,user_id\nsample-1,call,user-1\n",
        encoding="utf-8",
    )

    dataset = GestureDataset(
        manifest,
        images_dir,
        classes=["call", "stop"],
        input_size=224,
    )

    image, label = dataset[0]

    assert image.shape == (3, 224, 224)
    assert label == 0
    assert len(dataset) == 1


def test_gesture_dataset_rejects_missing_image(tmp_path):
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "image_id,class,user_id\nmissing,call,user-1\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        GestureDataset(
            manifest,
            tmp_path / "images",
            classes=["call"],
            input_size=224,
        )


def test_create_dataloaders_uses_config(tmp_path):
    images_dir = tmp_path / "images"
    class_dir = images_dir / "call"
    class_dir.mkdir(parents=True)

    for image_id in ("train-1", "train-2", "val-1"):
        Image.new("RGB", (32, 32), color="white").save(
            class_dir / f"{image_id}.jpg"
        )

    manifest_dir = tmp_path / "splits"
    manifest_dir.mkdir()

    (manifest_dir / "train.csv").write_text(
        "image_id,class,user_id\n"
        "train-1,call,user-1\n"
        "train-2,call,user-2\n",
        encoding="utf-8",
    )
    (manifest_dir / "validation.csv").write_text(
        "image_id,class,user_id\n"
        "val-1,call,user-3\n",
        encoding="utf-8",
    )

    config = {
        "model": {"input_size": 224},
        "training": {
            "seed": 42,
            "batch_size": 2,
            "num_workers": 0,
        },
        "dataset": {
            "manifest_dir": str(manifest_dir),
            "images_dir": str(images_dir),
            "train_file": "train.csv",
            "validation_file": "validation.csv",
            "classes": ["call"],
        },
    }

    train_loader, val_loader = create_dataloaders(config)

    assert len(train_loader.dataset) == 2
    assert len(val_loader.dataset) == 1
    assert next(iter(train_loader))[0].shape == (2, 3, 224, 224)


def test_run_epoch_calculates_loss_and_metrics():
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(3 * 4 * 4, 2),
    )
    images = torch.rand(4, 3, 4, 4)
    labels = torch.tensor([0, 1, 0, 1])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(images, labels),
        batch_size=2,
    )
    criterion = torch.nn.CrossEntropyLoss()

    metrics = run_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
    )

    assert metrics["loss"] > 0
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1


def test_save_history_writes_csv(tmp_path):
    history = [
        {
            "epoch": 1,
            "train_loss": 1.2,
            "train_accuracy": 0.5,
            "train_macro_f1": 0.4,
            "validation_loss": 1.1,
            "validation_accuracy": 0.6,
            "validation_macro_f1": 0.5,
        }
    ]

    output_path = tmp_path / "results" / "history.csv"
    save_history(history, output_path)

    with output_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"
    assert float(rows[0]["validation_loss"]) == pytest.approx(1.1)
