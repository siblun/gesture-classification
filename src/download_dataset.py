"""Выборочная загрузка JPEG HaGRID по HTTP Range и проверка локальных файлов.

Модуль использует manifest как список единственных кандидатов на загрузку;
целые ZIP-архивы изображений на диск не сохраняются.
"""

from __future__ import annotations

import os
import io
from pathlib import Path
from collections import Counter

from PIL import Image

from src.hagrid_config import ARCHIVE_URLS
from src.hagrid_remote import RemoteHagridArchive
from src.manifest import load_manifest


MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_DIR = Path("data/processed/images")


def download_image(
    archive: RemoteHagridArchive,
    image_id: str,
    class_name: str,
    output_dir: Path = OUTPUT_DIR,
    reuse_existing: bool = True,
) -> Path:
    """Получить JPEG из удалённого архива и сохранить его атомарно.

    При `reuse_existing=True` корректный локальный JPEG возвращается без
    запроса к сети. Для `one` запись находится в корне ZIP, для остальных
    классов – в каталоге класса.

    Args:
        archive: клиент ZIP-архива класса.
        image_id: идентификатор изображения из manifest.
        class_name: имя класса и локального каталога.
        output_dir: корень локального дерева изображений.
        reuse_existing: разрешить возврат существующего валидного JPEG.

    Returns:
        Путь сохранённого или повторно использованного файла.

    Raises:
        FileNotFoundError: JPEG отсутствует в удалённом архиве.
        RuntimeError: Range-запрос или чтение ZIP не выполнено.
        ValueError: полученные байты не являются корректным JPEG.
    """
    class_dir = output_dir / class_name
    class_dir.mkdir(parents=True, exist_ok=True)

    output_path = class_dir / f"{image_id}.jpg"

    if reuse_existing and _is_jpeg(output_path):
        return output_path

    filename = (
        f"{image_id}.jpg"
        if class_name == "one"
        else f"{class_name}/{image_id}.jpg"
    )
    image_data = archive.get_file(filename)
    if not _valid_jpeg(image_data):
        raise ValueError(f"Downloaded content is not a complete JPEG: {filename}")
    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    try:
        temporary_path.write_bytes(image_data)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return output_path


def _valid_jpeg(data: bytes) -> bool:
    """Проверить формат и целостность JPEG-байтов средствами Pillow."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                return False
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def _is_jpeg(path: Path) -> bool:
    """Проверить, что локальный файл существует и Pillow распознаёт его как JPEG."""
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return False
            image.verify()
        return True
    except OSError:
        return False


def download_samples(
    samples: list[dict[str, str]],
    output_dir: Path = OUTPUT_DIR,
    archive_urls: dict[str, str] = ARCHIVE_URLS,
    archive_factory=RemoteHagridArchive,
    reusable_manifest: list[dict[str, str]] | None = None,
) -> dict[str, int]:
    """Скачать строки manifest, повторно используя только подтверждённые JPEG.

    Для повторного использования строка `(class, image_id, user_id)` должна
    присутствовать в `reusable_manifest`, а файл должен пройти проверку JPEG.
    Если аргумент не задан, текущие строки считаются подтверждёнными.

    Args:
        samples: строки, которые требуется получить.
        output_dir: корень локальных изображений.
        archive_urls: отображение классов на URL архивов.
        archive_factory: фабрика клиентов удалённых ZIP (удобна для подмены).
        reusable_manifest: предыдущий manifest, разрешающий повторное использование.

    Returns:
        Счётчики `downloaded`, `skipped`, `failed` и байты для двух успешных исходов.
        Ошибки отдельных изображений учитываются и не прерывают оставшуюся загрузку.
    """
    archives = {}
    counts = Counter()
    previous_rows = samples if reusable_manifest is None else reusable_manifest
    reusable_keys = {
        (row.get("class"), row.get("image_id"), row.get("user_id"))
        for row in previous_rows
    }
    for index, sample in enumerate(samples, start=1):
        image_id = sample["image_id"]
        class_name = sample["class"]
        if class_name not in archive_urls or Path(image_id).name != image_id:
            counts["failed"] += 1
            print(f"[{index}/{len(samples)}] FAIL invalid manifest row: {sample}")
            continue
        output_path = output_dir / class_name / f"{image_id}.jpg"
        sample_key = (class_name, image_id, sample.get("user_id"))
        if sample_key in reusable_keys and _is_jpeg(output_path):
            counts["skipped"] += 1
            counts["skipped_bytes"] += output_path.stat().st_size
            print(f"[{index}/{len(samples)}] SKIP {class_name}/{image_id}.jpg")
            continue
        try:
            if class_name not in archives:
                archives[class_name] = archive_factory(archive_urls[class_name])
            archive = archives[class_name]
            downloaded_path = download_image(
                archive,
                image_id,
                class_name,
                output_dir=output_dir,
                reuse_existing=False,
            )
            counts["downloaded"] += 1
            counts["downloaded_bytes"] += downloaded_path.stat().st_size
            print(f"[{index}/{len(samples)}] OK   {class_name}/{image_id}.jpg")
        except Exception as error:
            counts["failed"] += 1
            print(f"[{index}/{len(samples)}] FAIL {class_name}/{image_id}.jpg: {error}")
    keys = ("downloaded", "skipped", "failed", "downloaded_bytes", "skipped_bytes")
    return {key: counts[key] for key in keys}


def count_images_by_class(samples: list[dict[str, str]], output_dir: Path = OUTPUT_DIR) -> dict[str, int]:
    """Подсчитать валидные JPEG для записей manifest по каждому классу.

    Файлы, не перечисленные в `samples`, в подсчёт не включаются.

    Args:
        samples: строки выборки, для которых проверяются файлы.
        output_dir: каталог изображений, сгруппированных по классам.

    Returns:
        Словарь количества найденных JPEG по классам из `samples`.
    """
    return {
        class_name: sum(
            1 for sample in samples
            if sample["class"] == class_name and _is_jpeg(output_dir / class_name / f"{sample['image_id']}.jpg")
        )
        for class_name in sorted({sample["class"] for sample in samples})
    }


def main() -> None:
    """Прочитать manifest и скачать отсутствующие изображения.

    Читает `data/processed/manifest.csv`, пишет JPEG в
    `data/processed/images/`; существующие файлы пропускает.

    При ошибках отдельных загрузок завершает программу с кодом 1.
    """
    samples = load_manifest(MANIFEST_PATH)

    counts = download_samples(samples)
    found_by_class = count_images_by_class(samples)

    print()
    print("Download finished.")
    print(f"Downloaded: {counts['downloaded']}")
    print(f"Skipped:    {counts['skipped']}")
    print(f"Failed:     {counts['failed']}")
    print(f"Total:      {len(samples)}")
    print(f"JPEGs by class: {found_by_class}")
    if counts["failed"] or sum(found_by_class.values()) != len(samples):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
