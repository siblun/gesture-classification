"""Чтение отдельных записей ZIP HaGRID выборочными HTTP Range-запросами."""

from __future__ import annotations

import struct
import urllib.request
from dataclasses import dataclass


@dataclass
class ZipEntry:
    """Поля центрального каталога, необходимые для чтения одной ZIP-записи."""

    filename: str
    compression: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int


class RemoteHagridArchive:
    """Получать отдельные записи удалённого ZIP без загрузки всего архива.

    Сервер должен поддерживать HTTP Range и предоставлять Content-Length.
    Обрабатываются обычный ZIP и ZIP64 central directory, методы хранения и
    DEFLATE. Центральный каталог кэшируется на время жизни экземпляра.
    """

    ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
    ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
    CENTRAL_DIRECTORY_SIGNATURE = b"PK\x01\x02"

    def __init__(self, url: str) -> None:
        """Создать клиент архива.

        Args:
            url: URL ZIP-архива, поддерживающего HTTP Range.
        """
        self.url = url
        self._central_directory: bytes | None = None
        self._archive_size: int | None = None

    def _request_range(self, start: int, end: int) -> bytes:
        """Запросить диапазон байтов с включёнными границами.

        Args:
            start: смещение первого байта.
            end: смещение последнего байта.

        Returns:
            Полученные байты диапазона.

        Raises:
            RuntimeError: сервер не поддержал Range или вернул неверный диапазон.
            urllib.error.URLError: сетевой запрос завершился ошибкой.
        """

        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
        )

        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status if hasattr(response, "status") else response.getcode()
            if status != 206:
                raise RuntimeError("Server did not honor HTTP Range (expected 206).")
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-{end}/"):
                raise RuntimeError(f"Invalid Content-Range response: {content_range!r}")
            data = response.read()
        if len(data) != end - start + 1:
            raise RuntimeError(
                f"Range {start}-{end} returned {len(data)} bytes; "
                f"expected {end - start + 1}."
            )
        return data

    def _get_archive_size(self) -> int:
        """Получить и кэшировать размер архива из HTTP `Content-Length`.

        Raises:
            RuntimeError: заголовок `Content-Length` отсутствует.
            ValueError: значение заголовка не является целым числом.
        """

        if self._archive_size is not None:
            return self._archive_size

        request = urllib.request.Request(self.url, method="HEAD")

        with urllib.request.urlopen(request, timeout=30) as response:
            content_length = response.headers.get("Content-Length")

        if content_length is None:
            raise RuntimeError("Server did not provide Content-Length")

        archive_size = int(content_length)
        self._archive_size = archive_size

        return archive_size

    def _read_central_directory(self) -> bytes:
        """Прочитать central directory, используя хвост ZIP/ZIP64.

        Сначала запрашивается последний мегабайт архива, затем отдельными
        Range-запросами – запись EOCD и сам каталог. Результат кэшируется.

        Raises:
            RuntimeError: структура EOCD/ZIP64 некорректна или отсутствует.
        """

        if self._central_directory is not None:
            return self._central_directory

        archive_size = self._get_archive_size()

        tail_size = min(1_048_576, archive_size)

        tail_start = archive_size - tail_size
        tail = self._request_range(tail_start, archive_size - 1)

        locator_pos = tail.rfind(self.ZIP64_LOCATOR_SIGNATURE)
        if locator_pos >= 0:
            zip64_eocd_offset = struct.unpack_from("<Q", tail, locator_pos + 8)[0]
            eocd_data = self._request_range(zip64_eocd_offset, zip64_eocd_offset + 55)
            if not eocd_data.startswith(self.ZIP64_EOCD_SIGNATURE):
                raise RuntimeError("Invalid ZIP64 EOCD record")
            central_directory_size = struct.unpack_from("<Q", eocd_data, 40)[0]
            central_directory_offset = struct.unpack_from("<Q", eocd_data, 48)[0]
        else:
            eocd_pos = tail.rfind(b"PK\x05\x06")
            if eocd_pos < 0 or len(tail) < eocd_pos + 22:
                raise RuntimeError("ZIP EOCD record not found")
            eocd = tail[eocd_pos:eocd_pos + 22]
            central_directory_size = struct.unpack_from("<I", eocd, 12)[0]
            central_directory_offset = struct.unpack_from("<I", eocd, 16)[0]
            if central_directory_size == 0xFFFFFFFF or central_directory_offset == 0xFFFFFFFF:
                raise RuntimeError("ZIP64 EOCD locator not found")

        central_directory = self._request_range(
            central_directory_offset,
            central_directory_offset + central_directory_size - 1,
        )
        self._central_directory = central_directory

        return central_directory

    def _find_entry(self, filename: str) -> ZipEntry:
        """Найти запись центрального каталога по точному имени.

        Args:
            filename: путь записи внутри архива.

        Returns:
            Метаданные `ZipEntry`.

        Raises:
            FileNotFoundError: запись с таким именем отсутствует.
            RuntimeError: ZIP64 extra-поле содержит неверное смещение.
        """

        data = self._read_central_directory()

        position = 0

        while position < len(data):
            if data[position:position + 4] != self.CENTRAL_DIRECTORY_SIGNATURE:
                break

            fields = struct.unpack_from(
                "<4s6H3I5H2I",
                data,
                position,
            )

            (
                _signature,
                _version_made,
                _version_needed,
                flags,
                compression,
                _mod_time,
                _mod_date,
                crc32,
                compressed_size,
                uncompressed_size,
                filename_length,
                extra_length,
                comment_length,
                _disk_number,
                _internal_attributes,
                _external_attributes,
                local_header_offset,
            ) = fields

            filename_start = position + 46
            filename_end = filename_start + filename_length

            entry_filename = data[
                filename_start:filename_end
            ].decode("utf-8", errors="replace")

            extra_start = filename_end
            extra_end = extra_start + extra_length
            extra = data[extra_start:extra_end]

            if entry_filename == filename:
                if local_header_offset == 0xFFFFFFFF:
                    local_header_offset = self._parse_zip64_offset(extra)

                return ZipEntry(
                    filename=entry_filename,
                    compression=compression,
                    crc32=crc32,
                    compressed_size=compressed_size,
                    uncompressed_size=uncompressed_size,
                    local_header_offset=local_header_offset,
                )

            position = extra_end + comment_length

        raise FileNotFoundError(filename)

    def get_file(self, filename: str) -> bytes:
        """Загрузить байты одной записи, распаковать и проверить её целостность.

        Запрашиваются локальный заголовок и диапазон сжатых данных; результат
        целиком возвращается в памяти. Проверяются размер и CRC32.

        Args:
            filename: точное имя записи внутри ZIP.

        Returns:
            Распакованные байты файла.

        Raises:
            FileNotFoundError: указанная запись отсутствует.
            RuntimeError: повреждён заголовок, размер или CRC записи.
            NotImplementedError: метод сжатия не поддерживается.
            urllib.error.URLError: Range-запрос завершился сетевой ошибкой.
        """

        entry = self._find_entry(filename)

        # Сначала читается фиксированная часть локального заголовка,
        # чтобы вычислить начало сжатых данных без загрузки соседних записей.
        header_start = entry.local_header_offset
        header_end = header_start + 30 - 1

        header = self._request_range(header_start, header_end)

        if header[:4] != b"PK\x03\x04":
            raise RuntimeError(
                f"Invalid local file header for {filename}"
            )

        (
            _signature,
            _version_needed,
            _flags,
            compression,
            _mod_time,
            _mod_date,
            _crc32,
            _compressed_size,
            _uncompressed_size,
            filename_length,
            extra_length,
        ) = struct.unpack_from("<4s5H3I2H", header)

        data_start = (
            header_start
            + 30
            + filename_length
            + extra_length
        )

        data_end = data_start + entry.compressed_size - 1

        compressed_data = self._request_range(
            data_start,
            data_end,
        )

        if len(compressed_data) != entry.compressed_size:
            raise RuntimeError(
                f"Expected {entry.compressed_size} bytes, "
                f"got {len(compressed_data)}"
            )

        if compression == 0:
            data = compressed_data
        elif compression == 8:
            import zlib

            data = zlib.decompress(
                compressed_data,
                -15,
            )
        else:
            raise NotImplementedError(
                f"Unsupported ZIP compression method: {compression}"
            )

        if len(data) != entry.uncompressed_size:
            raise RuntimeError(
                f"Expected {entry.uncompressed_size} uncompressed bytes, got {len(data)}"
            )
        import zlib

        if zlib.crc32(data) & 0xFFFFFFFF != entry.crc32:
            raise RuntimeError(f"CRC check failed for {filename}")
        return data
    
    @staticmethod
    def _parse_zip64_offset(extra: bytes) -> int:
        """Извлечь смещение локального заголовка из ZIP64 extra-поля.

        Args:
            extra: байты дополнительного поля записи central directory.

        Returns:
            Абсолютное смещение локального заголовка в ZIP.

        Raises:
            RuntimeError: ZIP64 extra-поле отсутствует или повреждено.
        """

        position = 0

        while position + 4 <= len(extra):
            field_id, field_size = struct.unpack_from(
                "<HH",
                extra,
                position,
            )

            field_start = position + 4
            field_end = field_start + field_size

            if field_id == 0x0001:
                field = extra[field_start:field_end]

                if len(field) < 8:
                    raise RuntimeError("Invalid ZIP64 extra field")

                return struct.unpack_from("<Q", field, 0)[0]

            position = field_end

        raise RuntimeError("ZIP64 local header offset not found")
