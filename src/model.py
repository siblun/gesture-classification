"""Загрузка конфигурации, EfficientNet-B0 и checkpoint модели."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch import optim
from torchvision import models


CONFIG_PATH = Path("configs/model.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Загрузить YAML-конфигурацию модели.

    Args:
        path: путь к файлу конфигурации.

    Returns:
        Содержимое YAML в виде словаря.

    Raises:
        OSError: файл недоступен.
        yaml.YAMLError: YAML синтаксически некорректен.
    """
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_model(
    config: dict[str, Any],
    pretrained: bool | None = None,
) -> nn.Module:
    """Создать EfficientNet-B0 с классификатором заданного размера.

    `config` задаёт архитектуру, число классов и заморозку backbone.
    `pretrained=None` использует значение `model.pretrained`; явное значение
    переопределяет его. При `True` torchvision может загрузить ImageNet-веса.

    Args:
        config: словарь настроек секции `model`.
        pretrained: явное переопределение загрузки ImageNet-весов.

    Returns:
        EfficientNet-B0 с заменённым классификатором.

    Raises:
        ValueError: указано имя архитектуры, отличное от `efficientnet_b0`.
    """
    model_config = config["model"]
    model_name = model_config["name"]

    if model_name != "efficientnet_b0":
        raise ValueError(f"Unsupported model architecture: {model_name}")

    use_pretrained = (
        model_config["pretrained"] if pretrained is None else pretrained
    )
    weights = models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
    model = models.efficientnet_b0(weights=weights)

    if model_config["freeze_backbone"]:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        in_features,
        model_config["num_classes"],
    )

    return model


def build_loss(config: dict[str, Any]) -> nn.Module:
    """Создать функцию потерь, указанную в `training.loss`.

    Args:
        config: словарь конфигурации с секцией `training`.

    Returns:
        `nn.CrossEntropyLoss` для поддерживаемого `cross_entropy`.

    Raises:
        ValueError: функция потерь не поддерживается.
    """
    loss_name = config["training"]["loss"]

    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()

    raise ValueError(f"Unsupported loss function: {loss_name}")


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> optim.Optimizer:
    """Создать optimizer для обучаемых параметров модели.

    Использует имя, learning rate и weight decay из секции `training`.

    Args:
        model: модель, параметры которой оптимизируются.
        config: словарь с именем optimizer и его параметрами.

    Returns:
        Настроенный экземпляр `torch.optim.Optimizer`.

    Raises:
        ValueError: указанный optimizer не поддерживается.
    """
    training_config = config["training"]
    optimizer_name = training_config["optimizer"].lower()

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if optimizer_name == "adam":
        return optim.Adam(
            parameters,
            lr=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
) -> None:
    """Сохранить `state_dict` модели в checkpoint `path`.

    Создаёт родительские каталоги при необходимости; формат файла — обычный
    state dict PyTorch.

    Args:
        model: модель для сохранения.
        path: путь файла checkpoint.

    Raises:
        OSError: каталог или checkpoint нельзя создать/записать.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), checkpoint_path)


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Безопасно загрузить state dict в существующую модель.

    Загружает файл с `weights_only=True` и строго проверяет совпадение ключей
    и форм тензоров. Возвращает переданную модель с восстановленными весами.

    Args:
        model: уже созданная модель с целевой архитектурой.
        path: путь checkpoint.
        device: устройство, на котором читаются тензоры.

    Returns:
        Переданная модель с загруженными весами.

    Raises:
        OSError: checkpoint недоступен.
        RuntimeError: ключи или размеры тензоров не совпадают с моделью.
    """
    checkpoint_path = Path(path)
    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)

    return model


def load_trained_model(
    config: dict[str, Any],
    device: torch.device | str,
) -> nn.Module:
    """Создать модель без ImageNet-весов и восстановить checkpoint.

    Берёт путь из `config["checkpoint"]["path"]`, переносит модель на `device`
    и возвращает её в режиме eval.

    Args:
        config: конфигурация модели и checkpoint.
        device: целевое устройство вычислений.

    Returns:
        Модель в режиме оценки с загруженными весами.
    """
    model = build_model(config, pretrained=False).to(device)
    model = load_checkpoint(
        model,
        config["checkpoint"]["path"],
        device=device,
    )
    model.eval()
    return model
