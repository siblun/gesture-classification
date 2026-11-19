
"""Run gesture classification on a single image."""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torchvision import transforms

from src.model import build_model, load_checkpoint
from src.train import select_device


def load_image(image_path: Path, input_size: int) -> torch.Tensor:
    """Load and preprocess an image using the training transformations."""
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
    """Predict the gesture class and confidence for one image."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = select_device()

    model = build_model(config).to(device)
    model = load_checkpoint(
        model,
        config["checkpoint"]["path"],
        device=device,
    )
    model.eval()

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

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    predicted_class, confidence = predict(image_path, config)

    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
