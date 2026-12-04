"""Загрузка, безопасное извлечение и проверка train-аннотаций HaGRIDv2."""

from __future__ import annotations

import json
import http.client
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.prepare_dataset import CLASSES, SAMPLES_PER_CLASS

ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)
ARCHIVE_PATH = Path("data/raw/annotations/annotations.zip")
ANNOTATIONS_DIR = Path("data/raw/annotations/train")
CHUNK_SIZE = 1024 * 1024


def _validate_archive_index(archive_path: Path, classes: tuple[str, ...]) -> None:
    """Проверить ZIP и наличие train JSON для запрошенных классов.

    Функция проверяет каталог архива, но не распаковывает его содержимое.
    Raises:
        ValueError: файл не является ZIP или в нём отсутствует нужный JSON.
    """
    if not zipfile.is_zipfile(archive_path):
        raise ValueError(f"Not a ZIP archive: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        for class_name in classes:
            _annotation_member(archive, class_name)


def _download_archive(
    url: str,
    archive_path: Path,
    classes: tuple[str, ...],
) -> None:
    """Скачать архив аннотаций с возможностью продолжить частичную загрузку.

    Записывает данные во временный `.part` файл и переносит его в
    `archive_path` только после проверки ZIP и нужных записей. При сетевой
    ошибке частичный файл остаётся для повторного запуска.

    Args:
        url: адрес официального ZIP.
        archive_path: путь итогового архива.
        classes: классы, JSON которых должны присутствовать в ZIP.

    Raises:
        RuntimeError: загрузка прервана, Range-ответ некорректен или ZIP невалиден.
    """
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = archive_path.with_suffix(archive_path.suffix + ".part")
    if partial_path.exists() and zipfile.is_zipfile(partial_path):
        try:
            _validate_archive_index(partial_path, classes)
            partial_path.replace(archive_path)
            return
        except (OSError, zipfile.BadZipFile):
            pass
        except ValueError:
            pass
    offset = partial_path.stat().st_size if partial_path.exists() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")

    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if offset and error.code == 416:
            partial_path.unlink(missing_ok=True)
            return _download_archive(url, archive_path, classes)
        raise RuntimeError(
            f"Could not download annotations from {url}: {error}. "
            f"A partial download, if any, is kept at {partial_path}."
        ) from error
    except (OSError, urllib.error.URLError) as error:
        raise RuntimeError(
            f"Could not download annotations from {url}: {error}. "
            f"A partial download, if any, is kept at {partial_path}."
        ) from error

    with response:
        status = response.status if hasattr(response, "status") else response.getcode()
        if offset and status != 206:
            # Если сервер проигнорировал Range, перезаписываем частичный файл целиком.
            offset = 0
        elif offset:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise RuntimeError(
                    "Annotation server returned an invalid Content-Range; "
                    "the partial archive was left untouched."
                )

        mode = "ab" if offset else "wb"
        try:
            with partial_path.open(mode) as output:
                while chunk := response.read(CHUNK_SIZE):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError(
                f"Could not save annotation archive: {error}. "
                f"Retry the command to resume from {partial_path}."
            ) from error

    if not zipfile.is_zipfile(partial_path):
        raise RuntimeError(
            f"Downloaded annotation archive is incomplete or invalid: {partial_path}. "
            "Retry the command to resume the download."
        )
    try:
        _validate_archive_index(partial_path, classes)
    except (OSError, zipfile.BadZipFile, ValueError) as error:
        raise RuntimeError(f"Invalid annotation ZIP: {error}") from error
    partial_path.replace(archive_path)


def _annotation_member(archive: zipfile.ZipFile, class_name: str) -> str:
    """Найти единственный train JSON класса в архиве.

    Сопоставление по последним компонентам пути допускает внешний каталог-обёртку,
    но содержимое всегда записывается под безопасным локальным именем класса.
    Raises:
        ValueError: запись отсутствует или найдены несколько подходящих путей.
    """
    expected_suffix = ("train", f"{class_name}.json")
    matches = []
    for member in archive.namelist():
        parts = PurePosixPath(member).parts
        if len(parts) >= 2 and parts[-2:] == expected_suffix:
            matches.append(member)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one train annotation for class '{class_name}' in archive; "
            f"found {len(matches)}."
        )
    return matches[0]


def validate_annotation_file(path: Path, class_name: str) -> int:
    """Проверить JSON класса и вернуть число уникальных `user_id`.

    Ожидается непустой объект, где ключом служит `image_id`, а значением –
    объект с непустым строковым `user_id`.

    Args:
        path: путь к JSON-файлу.
        class_name: имя класса для пояснения ошибок.

    Returns:
        Число уникальных пользователей в файле.

    Raises:
        ValueError: JSON повреждён или имеет неверную структуру.
    """
    try:
        with path.open("r", encoding="utf-8") as source:
            records = json.load(source)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON for class '{class_name}': {error}") from error
    if not isinstance(records, dict) or not records:
        raise ValueError(f"Annotations for '{class_name}' must be a non-empty JSON object.")

    users = set()
    for image_id, annotation in records.items():
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"Class '{class_name}' contains an invalid image_id.")
        if not isinstance(annotation, dict):
            raise ValueError(f"Annotation '{image_id}' in '{class_name}' must be an object.")
        user_id = annotation.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Annotation '{image_id}' in '{class_name}' has no valid user_id.")
        users.add(user_id)
    return len(users)


def _validate_user_count(path: Path, class_name: str, samples_per_class: int) -> None:
    """Проверить, хватает ли классу уникальных пользователей для отбора."""
    unique_users = validate_annotation_file(path, class_name)
    if unique_users < samples_per_class:
        raise ValueError(
            f"Class '{class_name}' has {unique_users} unique users; "
            f"at least {samples_per_class} are required."
        )


def extract_train_annotations(
    archive_path: Path = ARCHIVE_PATH,
    output_dir: Path = ANNOTATIONS_DIR,
    classes: tuple[str, ...] = tuple(CLASSES),
    samples_per_class: int = SAMPLES_PER_CLASS,
) -> None:
    """Извлечь только train JSON выбранных классов и проверить их содержимое.

    Записи читаются в промежуточный каталог, проверяются и затем перемещаются
    в `output_dir`; пути из ZIP напрямую на файловую систему не извлекаются.

    Args:
        archive_path: проверенный ZIP аннотаций.
        output_dir: каталог для JSON выбранных классов.
        classes: классы, файлы которых нужно извлечь.
        samples_per_class: минимальное требуемое число уникальных пользователей.

    Raises:
        ValueError: файл класса, JSON-структура или число пользователей не подходят.
        zipfile.BadZipFile: архив или сжатая запись повреждены.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        staged = output_dir.with_name(output_dir.name + ".staging")
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir(parents=True)
        try:
            for class_name in classes:
                member = _annotation_member(archive, class_name)
                destination = staged / f"{class_name}.json"
                with archive.open(member) as source, destination.open("wb") as target:
                    while chunk := source.read(CHUNK_SIZE):
                        target.write(chunk)
                _validate_user_count(destination, class_name, samples_per_class)
            for class_name in classes:
                (staged / f"{class_name}.json").replace(output_dir / f"{class_name}.json")
        finally:
            shutil.rmtree(staged, ignore_errors=True)


def ensure_annotations(
    archive_path: Path = ARCHIVE_PATH,
    output_dir: Path = ANNOTATIONS_DIR,
    url: str = ANNOTATIONS_URL,
    classes: tuple[str, ...] = tuple(CLASSES),
    samples_per_class: int = SAMPLES_PER_CLASS,
) -> None:
    """Подготовить аннотации: проверить локальный архив или скачать его.

    Валидный ZIP повторно не загружается. Извлекаются только указанные классы;
    сетевые и структурные ошибки передаются вызывающему коду.

    Args:
        archive_path: путь локального ZIP.
        output_dir: каталог извлечённых train JSON.
        url: адрес источника, используемый при отсутствии валидного ZIP.
        classes: классы, требуемые текущей конфигурации.
        samples_per_class: минимум пользователей на класс.

    Raises:
        RuntimeError: скачивание или чтение архива завершилось ошибкой.
        ValueError: аннотации не соответствуют ожидаемой структуре.
        OSError: локальные файлы не удаётся прочитать или записать.
    """
    if archive_path.exists():
        try:
            _validate_archive_index(archive_path, classes)
        except (OSError, zipfile.BadZipFile, ValueError):
            archive_path.unlink()
    if not archive_path.exists():
        _download_archive(url, archive_path, classes)
    try:
        extract_train_annotations(archive_path, output_dir, classes, samples_per_class)
    except zipfile.BadZipFile as error:
        archive_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"A required annotation entry is corrupt: {error}. "
            "The archive was removed; rerun the command to download it again."
        ) from error
