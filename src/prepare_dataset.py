import csv
import json
import random
from pathlib import Path


ANNOTATIONS_DIR = Path("data/raw/annotations/train")
OUTPUT_PATH = Path("data/processed/manifest.csv")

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

SAMPLES_PER_CLASS = 500
SEED = 42


def load_annotations():
    data = {}

    for class_name in CLASSES:
        path = ANNOTATIONS_DIR / f"{class_name}.json"

        with path.open("r", encoding="utf-8") as file:
            annotations = json.load(file)

        data[class_name] = [
            {
                "image_id": image_id,
                "class": class_name,
                "user_id": annotation["user_id"],
            }
            for image_id, annotation in annotations.items()
        ]

    return data


def select_samples(data):
    random.seed(SEED)

    selected = []
    used_users = set()

    for class_name in CLASSES:
        candidates = data[class_name].copy()
        random.shuffle(candidates)

        class_selected = []

        for item in candidates:
            if item["user_id"] in used_users:
                continue

            class_selected.append(item)
            used_users.add(item["user_id"])

            if len(class_selected) == SAMPLES_PER_CLASS:
                break

        if len(class_selected) < SAMPLES_PER_CLASS:
            raise RuntimeError(
                f"Could not select {SAMPLES_PER_CLASS} samples "
                f"for class '{class_name}'. "
                f"Selected: {len(class_selected)}."
            )

        selected.extend(class_selected)

    return selected


def save_manifest(samples):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_id", "class", "user_id"],
        )

        writer.writeheader()
        writer.writerows(samples)


def main():
    data = load_annotations()
    samples = select_samples(data)
    save_manifest(samples)

    print(f"Selected samples: {len(samples)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")
    print(f"Unique users: {len({item['user_id'] for item in samples})}")
    print(f"Manifest: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()