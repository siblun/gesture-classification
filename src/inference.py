"""Подготовка одного изображения и получение предсказания обученной модели."""

import argparse
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision import transforms

from src.model import load_config, load_trained_model
from src.train import select_device


def load_image(image_path: Path, input_size: int) -> torch.Tensor:
    """Загрузить RGB-изображение, нормализовать и добавить batch-ось.

    Читает `image_path`; возвращает тензор формы (1, 3, input_size, input_size).

    Args:
        image_path: путь к изображению.
        input_size: целевая ширина и высота после Resize.

    Raises:
        OSError: файл изображения нельзя открыть или декодировать.
    """
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        return transform(image).unsqueeze(0)


def predict(
    image_path: Path,
    config: dict[str, Any],
) -> tuple[str, float]:
    """Предсказать класс и confidence для изображения.

    `config` задаёт checkpoint, размер входа и порядок классов. Возвращает
    имя класса и максимальную softmax-вероятность.

    Args:
        image_path: путь к входному изображению.
        config: конфигурация модели, checkpoint и списка классов.

    Returns:
        Пара из предсказанного имени класса и confidence от 0 до 1.

    Raises:
        FileNotFoundError: изображение не найдено.
        OSError: изображение или checkpoint нельзя прочитать.
        RuntimeError: веса checkpoint не соответствуют модели.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = select_device()

    model = load_trained_model(config, device)

    image_tensor = load_image(
        image_path,
        config["model"]["input_size"],
    ).to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_index = probabilities.max(dim=1)

    classes = config["dataset"]["classes"]
    predicted_class = classes[predicted_index.item()]

    return predicted_class, confidence.item()


def main() -> None:
    """Обработать `--image` и `--config`, вывести класс и confidence."""
    parser = argparse.ArgumentParser(
        description="Classify a hand gesture in an image.",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--config",
        default="configs/best_config.yaml",
        help="Path to the model configuration.",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    config_path = Path(args.config)

    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    config = load_config(config_path)

    predicted_class, confidence = predict(image_path, config)

    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
