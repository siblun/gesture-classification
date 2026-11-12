
"""Reproducible training pipeline for gesture classification."""

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import time
from datetime import datetime, timezone

from src.model import (
    build_loss,
    build_model,
    build_optimizer,
    save_checkpoint,
)


class GestureDataset(Dataset):
    """Load gesture images from a split CSV manifest."""

    def __init__(
        self,
        csv_path: str | Path,
        images_dir: str | Path,
        classes: list[str],
        input_size: int,
        augment: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.classes = classes
        self.class_to_index = {
            class_name: index
            for index, class_name in enumerate(classes)
        }

        with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
            self.samples = list(csv.DictReader(file))

        transform_list = [
            transforms.Resize((input_size, input_size)),
        ]

        if augment:
            transform_list.extend([
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1),
                ),
            ])

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.transform = transforms.Compose(transform_list)

        if not self.samples:
            raise ValueError(f"No samples found in {csv_path}")

        for sample in self.samples:
            if sample["class"] not in self.class_to_index:
                raise ValueError(f"Unknown class: {sample['class']}")

            image_path = (
                self.images_dir
                / sample["class"]
                / f"{sample['image_id']}.jpg"
            )
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image_path = (
            self.images_dir
            / sample["class"]
            / f"{sample['image_id']}.jpg"
        )

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image)

        label = self.class_to_index[sample["class"]]
        return image_tensor, label


def set_seed(seed: int) -> None:
    """Set random seeds for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    """Select the best available supported device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_dataloaders(
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation data loaders."""
    dataset_config = config["dataset"]
    training_config = config["training"]
    manifest_dir = Path(dataset_config["manifest_dir"])
    images_dir = Path(dataset_config["images_dir"])
    classes = dataset_config["classes"]
    input_size = config["model"]["input_size"]

    train_dataset = GestureDataset(
        manifest_dir / dataset_config["train_file"],
        images_dir,
        classes,
        input_size,
        augment=training_config.get("augment", False),
    )
    validation_dataset = GestureDataset(
        manifest_dir / dataset_config["validation_file"],
        images_dir,
        classes,
        input_size,
    )

    generator = torch.Generator()
    generator.manual_seed(training_config["seed"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=training_config["num_workers"],
        generator=generator,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=training_config["num_workers"],
        pin_memory=False,
    )

    return train_loader, validation_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run one training or evaluation epoch."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
    }


def save_history(history: list[dict[str, float]], path: str | Path) -> None:
    """Write epoch metrics to a CSV file."""
    history_path = Path(path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(history[0].keys())
    with history_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train(config: dict[str, Any]) -> list[dict[str, float]]:
    """Train the model and save the best validation checkpoint."""
    start_time = time.perf_counter()
    experiment_started_at = datetime.now(timezone.utc).isoformat()

    seed = config["training"]["seed"]
    set_seed(seed)

    device = select_device()
    print(f"Device: {device.type}")
    print(f"Seed: {seed}")

    train_loader, validation_loader = create_dataloaders(config)
    model = build_model(config).to(device)
    criterion = build_loss(config)
    optimizer = build_optimizer(model, config)

    epochs = config["training"]["epochs"]
    best_validation_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        validation_metrics = run_epoch(
            model, validation_loader, criterion, device
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss={row['train_loss']:.4f}, "
            f"train acc={row['train_accuracy']:.4f}, "
            f"val loss={row['validation_loss']:.4f}, "
            f"val acc={row['validation_accuracy']:.4f}, "
            f"val macro-F1={row['validation_macro_f1']:.4f}"
        )

        if row["validation_loss"] < best_validation_loss:
            best_validation_loss = row["validation_loss"]
            save_checkpoint(model, config["checkpoint"]["path"])
            print(f"Saved best checkpoint: {config['checkpoint']['path']}")

        save_history(history, config["history"]["path"])

    elapsed_seconds = time.perf_counter() - start_time
    experiment_finished_at = datetime.now(timezone.utc).isoformat()

    metadata = {
        "started_at": experiment_started_at,
        "finished_at": experiment_finished_at,
        "duration_seconds": round(elapsed_seconds, 2),
        "duration_minutes": round(elapsed_seconds / 60, 2),
        "device": device.type,
        "seed": seed,
        "epochs": epochs,
        "checkpoint": config["checkpoint"]["path"],
        "history": config["history"]["path"],
    }

    metadata_path = Path(config["checkpoint"]["path"]).with_name(
        Path(config["checkpoint"]["path"]).stem + "_metadata.yaml"
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(metadata, file, sort_keys=False)

    print(f"Training history saved: {config['history']['path']}")
    print(f"Training duration: {elapsed_seconds / 60:.2f} minutes")
    print(f"Experiment metadata saved: {metadata_path}")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the gesture classification model."
    )
    parser.add_argument(
        "--config",
        default="configs/model.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    train(config)


if __name__ == "__main__":
    main()
