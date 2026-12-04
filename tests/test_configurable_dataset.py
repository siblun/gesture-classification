from __future__ import annotations

import io
from collections import Counter

from PIL import Image

from src.download_dataset import download_samples
from src.prepare_dataset import select_samples
from src.split_dataset import split_dataset, validate_splits


def test_custom_classes_sample_count_and_split_ratios():
    classes = ("palm", "stop")
    data = {
        class_name: [
            {
                "image_id": f"{class_name}-{index}",
                "class": class_name,
                "user_id": f"user-{class_name}-{index}",
            }
            for index in range(200)
        ]
        for class_name in classes
    }

    samples = select_samples(data, classes, samples_per_class=200, seed=7)
    assert len(samples) == 400
    assert Counter(sample["class"] for sample in samples) == {"palm": 200, "stop": 200}

    splits = split_dataset(
        samples,
        {"train": 0.5, "validation": 0.25, "test": 0.25},
        seed=7,
    )
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 200,
        "validation": 100,
        "test": 100,
    }
    validate_splits(splits)


def test_image_is_not_reused_for_a_different_previous_manifest(tmp_path):
    class Archive:
        calls = 0

        def __init__(self, _url):
            pass

        def get_file(self, _member):
            self.calls += 1
            data = io.BytesIO()
            Image.new("RGB", (2, 2), color="red").save(data, format="JPEG")
            return data.getvalue()

    images_dir = tmp_path / "images"
    class_dir = images_dir / "palm"
    class_dir.mkdir(parents=True)
    Image.new("RGB", (2, 2), color="blue").save(class_dir / "sample.jpg")
    current = {"image_id": "sample", "class": "palm", "user_id": "user-current"}
    previous = {"image_id": "sample", "class": "palm", "user_id": "user-previous"}
    instances = []

    def factory(url):
        archive = Archive(url)
        instances.append(archive)
        return archive

    counts = download_samples(
        [current],
        output_dir=images_dir,
        archive_urls={"palm": "fixture"},
        archive_factory=factory,
        reusable_manifest=[previous],
    )
    assert counts["downloaded"] == 1
    assert counts["skipped"] == 0
    assert instances[0].calls == 1
