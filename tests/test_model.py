
"""Tests for the gesture classification model."""

import torch
import torch.nn as nn

from src.model import (
    build_loss,
    build_model,
    build_optimizer,
    load_checkpoint,
    load_config,
    save_checkpoint,
)


def test_model_output_shape():
    config = load_config()
    model = build_model(config)
    model.eval()

    with torch.no_grad():
        outputs = model(torch.randn(2, 3, 224, 224))

    assert outputs.shape == (2, 10)


def test_transfer_learning_freezes_backbone():
    config = load_config()
    model = build_model(config)

    assert all(
        not parameter.requires_grad
        for parameter in model.features.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.classifier.parameters()
    )


def test_loss_function():
    config = load_config()
    loss_fn = build_loss(config)

    logits = torch.randn(4, 10)
    labels = torch.tensor([0, 1, 2, 3])

    loss = loss_fn(logits, labels)

    assert isinstance(loss_fn, nn.CrossEntropyLoss)
    assert loss.item() > 0


def test_optimizer_uses_trainable_parameters():
    config = load_config()
    model = build_model(config)
    optimizer = build_optimizer(model, config)

    trainable_parameters = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }
    optimized_parameters = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    assert optimized_parameters == trainable_parameters


def test_checkpoint_save_and_load(tmp_path):
    config = load_config()
    model = build_model(config)
    model.eval()

    checkpoint_path = tmp_path / "model.pth"
    save_checkpoint(model, checkpoint_path)

    restored_model = build_model(config)
    load_checkpoint(restored_model, checkpoint_path)
    restored_model.eval()

    sample = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        original_output = model(sample)
        restored_output = restored_model(sample)

    assert torch.allclose(original_output, restored_output)
