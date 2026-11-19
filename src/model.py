
"""EfficientNet-B0 model utilities for gesture classification."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch import optim
from torchvision import models


CONFIG_PATH = Path("configs/model.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load model configuration from a YAML file."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_model(
    config: dict[str, Any],
    pretrained: bool | None = None,
) -> nn.Module:
    """Build a configured EfficientNet model using transfer learning."""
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
    """Create the configured loss function."""
    loss_name = config["training"]["loss"]

    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()

    raise ValueError(f"Unsupported loss function: {loss_name}")


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> optim.Optimizer:
    """Create an optimizer for trainable model parameters."""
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
    """Save model weights to a checkpoint file."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), checkpoint_path)


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load model weights from a checkpoint file."""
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
    """Build a model and restore its trained weights for inference."""
    model = build_model(config, pretrained=False).to(device)
    model = load_checkpoint(
        model,
        config["checkpoint"]["path"],
        device=device,
    )
    model.eval()
    return model
