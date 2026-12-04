"""Смоделировать разделение исходных пользователей HaGRID по группам."""

import json
import random
from collections import defaultdict
from pathlib import Path


ANNOTATIONS_DIR = Path("data/raw/annotations/train")

CLASSES = [
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "ok",
    "one",
    "palm",
    "peace",
    "stop",
]

SEED = 42


def load_annotations():
    """Прочитать пары `image_id`/`user_id` из train JSON выбранных классов.

    Returns:
        Словарь списков пар, сгруппированных по имени класса.

    Raises:
        OSError, json.JSONDecodeError: файл аннотаций недоступен или повреждён.
        KeyError: запись не содержит `user_id`.
    """
    data = defaultdict(list)

    for class_name in CLASSES:
        path = ANNOTATIONS_DIR / f"{class_name}.json"

        with path.open("r", encoding="utf-8") as file:
            annotations = json.load(file)

        for image_id, annotation in annotations.items():
            user_id = annotation["user_id"]
            data[class_name].append((image_id, user_id))

    return data


def main():
    """Посчитать доступные изображения при условном split пользователей.

    Использует seed 42 и доли 70/15/15; печатает статистику, но не создаёт
    split CSV и не меняет файлы проекта.

    Это диагностическая модель group split по пользователям, а не алгоритм
    `src.split_dataset`. Порядок пользователей сначала берётся из `set`, поэтому
    seed не гарантирует идентичный результат между разными процессами Python.
    """
    random.seed(SEED)

    data = load_annotations()

    # Собрать всех пользователей, встречающихся хотя бы в одном выбранном классе.
    all_users = set()

    for class_images in data.values():
        for _, user_id in class_images:
            all_users.add(user_id)

    # Преобразование set в список может менять исходный порядок между процессами.
    all_users = list(all_users)
    random.shuffle(all_users)

    train_users_count = int(len(all_users) * 0.70)
    val_users_count = int(len(all_users) * 0.15)

    train_users = set(all_users[:train_users_count])
    val_users = set(
        all_users[train_users_count:train_users_count + val_users_count]
    )
    test_users = set(
        all_users[train_users_count + val_users_count:]
    )

    print(f"Total users: {len(all_users)}")
    print(f"Train users: {len(train_users)}")
    print(f"Val users:   {len(val_users)}")
    print(f"Test users:  {len(test_users)}")
    print()

    print(
        f"{'Class':<20}"
        f"{'Train':>10}"
        f"{'Val':>10}"
        f"{'Test':>10}"
    )
    print("-" * 50)

    for class_name in CLASSES:
        counts = {
            "train": 0,
            "val": 0,
            "test": 0,
        }

        for _, user_id in data[class_name]:
            if user_id in train_users:
                counts["train"] += 1
            elif user_id in val_users:
                counts["val"] += 1
            elif user_id in test_users:
                counts["test"] += 1

        print(
            f"{class_name:<20}"
            f"{counts['train']:>10}"
            f"{counts['val']:>10}"
            f"{counts['test']:>10}"
        )


if __name__ == "__main__":
    main()
