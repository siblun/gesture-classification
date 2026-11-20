"""Загрузка выбранных изображений HaGRID из удалённых ZIP-архивов."""

from __future__ import annotations

from pathlib import Path

from src.hagrid_config import ARCHIVE_URLS
from src.hagrid_remote import RemoteHagridArchive
from src.manifest import load_manifest


MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_DIR = Path("data/processed/images")


def download_image(
    archive: RemoteHagridArchive,
    image_id: str,
    class_name: str,
) -> Path:
    """Скачать одно изображение, если локального файла ещё нет.

    Возвращает путь `<OUTPUT_DIR>/<class_name>/<image_id>.jpg`. Для класса
    `one` имя внутри удалённого архива отличается от остальных классов.
    """
    output_dir = OUTPUT_DIR / class_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{image_id}.jpg"

    if output_path.exists():
        return output_path

    filename = (
        f"{image_id}.jpg"
        if class_name == "one"
        else f"{class_name}/{image_id}.jpg"
    )
    image_data = archive.get_file(filename)

    output_path.write_bytes(image_data)

    return output_path


def main() -> None:
    """Прочитать manifest и скачать отсутствующие изображения.

    Читает `data/processed/manifest.csv`, пишет JPEG в
    `data/processed/images/`; существующие файлы пропускает.
    """
    samples = load_manifest(MANIFEST_PATH)

    archives: dict[str, RemoteHagridArchive] = {}

    downloaded = 0
    skipped = 0
    failed = 0

    for index, sample in enumerate(samples, start=1):
        image_id = sample["image_id"]
        class_name = sample["class"]

        output_path = OUTPUT_DIR / class_name / f"{image_id}.jpg"

        if output_path.exists():
            skipped += 1
            print(
                f"[{index}/{len(samples)}] "
                f"SKIP {class_name}/{image_id}.jpg"
            )
            continue

        try:
            if class_name not in archives:
                archives[class_name] = RemoteHagridArchive(
                    ARCHIVE_URLS[class_name]
                )

            download_image(
                archive=archives[class_name],
                image_id=image_id,
                class_name=class_name,
            )

            downloaded += 1

            print(
                f"[{index}/{len(samples)}] "
                f"OK   {class_name}/{image_id}.jpg"
            )

        except Exception as error:
            failed += 1

            print(
                f"[{index}/{len(samples)}] "
                f"FAIL {class_name}/{image_id}.jpg: {error}"
            )

    print()
    print("Download finished.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")
    print(f"Total:      {len(samples)}")


if __name__ == "__main__":
    main()
