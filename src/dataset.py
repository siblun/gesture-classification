"""Датасет изображений жестов и фабрика train/validation DataLoader."""

import csv
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class GestureDataset(Dataset):
    """Читать изображения по CSV-манифесту и выдавать тензоры с метками.

    CSV должен содержать `image_id` и `class`; изображения ищутся как
    `<images_dir>/<class>/<image_id>.jpg`. Конструктор проверяет манифест,
    классы и наличие файлов. `augment=True` включает случайные аугментации;
    нормализация соответствует ImageNet.
    """

    def __init__(
        self,
        csv_path: str | Path,
        images_dir: str | Path,
        classes: list[str],
        input_size: int,
        augment: bool = False,
    ) -> None:
        """Инициализировать датасет из CSV и каталога изображений.

        Args:
            csv_path: путь к split-манифесту.
            images_dir: корневой каталог изображений, сгруппированных по классам.
            classes: упорядоченный список классов и соответствующих индексов.
            input_size: сторона квадратного входного изображения в пикселях.
            augment: применять ли обучающие аугментации.

        Raises:
            OSError: CSV недоступен.
            ValueError: CSV пуст или содержит класс вне списка.
            FileNotFoundError: для строки CSV не найдено изображение.
        """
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
        """Вернуть число строк данных в CSV-манифесте."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Загрузить один JPEG и вернуть тензор и числовую метку.

        Args:
            index: индекс строки в манифесте.

        Returns:
            Пара из нормализованного RGB-тензора и индекса класса.

        Raises:
            IndexError: индекс выходит за границы набора.
            OSError: изображение не удаётся прочитать.
        """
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


def create_dataloaders(
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    """Создать DataLoader для train и validation из словаря конфигурации.

    Читает CSV, пути и параметры из секций `dataset`, `model`, `training`.
    Аугментация применяется только к train; seed используется генератором
    перемешивания train DataLoader. Возвращает пару загрузчиков.

    Args:
        config: конфигурация проекта с путями и настройками обучения.

    Returns:
        Пара `DataLoader` для train и validation.

    Raises:
        OSError, ValueError, FileNotFoundError: ошибки чтения CSV или данных.
    """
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
