"""Обучение EfficientNet-B0 и сохранение лучших весов по validation loss."""

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

import time
from datetime import datetime, timezone

from src.model import (
    build_loss,
    build_model,
    build_optimizer,
    load_config,
    save_checkpoint,
)
from src.dataset import GestureDataset, create_dataloaders


def set_seed(seed: int) -> None:
    """Установить seed генераторов Python, NumPy и PyTorch.

    При доступности CUDA настраивает все CUDA-устройства и включает
    детерминированное поведение cuDNN.

    Args:
        seed: целое начальное значение генераторов.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    """Выбрать CUDA, затем MPS, иначе CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Выполнить эпоху и вернуть loss, accuracy и macro-F1.

    Если передан `optimizer`, выполняется обучение; иначе — оценка без
    обновления весов. `loader` должен возвращать пары изображений и меток.

    Args:
        model: модель для прямого прохода.
        loader: набор мини-батчей изображений и меток.
        criterion: функция потерь.
        device: устройство вычислений.
        optimizer: optimizer для обучения; `None` включает режим оценки.

    Returns:
        Средние `loss`, `accuracy` и `macro_f1` по эпохе.

    Raises:
        ZeroDivisionError: loader не содержит образцов.
    """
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
    """Перезаписать CSV-файл накопленными метриками эпох.

    Args:
        history: строки метрик с одинаковым набором полей.
        path: путь CSV; родительский каталог создаётся при необходимости.

    Raises:
        IndexError: список истории пуст.
        OSError: файл нельзя создать или записать.
    """
    history_path = Path(path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(history[0].keys())
    with history_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train(config: dict[str, Any]) -> list[dict[str, float]]:
    """Обучить модель и сохранить checkpoint с минимальным val loss.

    Читает train/validation CSV и изображения по конфигурации. Создаёт
    checkpoint, CSV истории обучения и YAML metadata рядом с checkpoint;
    возвращает список метрик по эпохам.

    Args:
        config: словарь настроек модели, данных и обучения.

    Returns:
        Список словарей метрик по эпохам.

    Побочные эффекты:
        Печатает ход обучения и записывает checkpoint, историю и metadata.
    """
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
    """Прочитать CLI-параметр `--config` и запустить обучение."""
    parser = argparse.ArgumentParser(
        description="Train the gesture classification model."
    )
    parser.add_argument(
        "--config",
        default="configs/model.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))

    train(config)


if __name__ == "__main__":
    main()
