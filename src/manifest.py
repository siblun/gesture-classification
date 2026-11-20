"""Общие операции чтения CSV-манифестов выборки."""

import csv
from pathlib import Path


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Прочитать CSV с заголовком и вернуть строки как словари.

    Args:
        path: путь к CSV-манифесту.

    Returns:
        Список строк; ключи берутся из заголовка CSV.
    """
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
