"""Чтение отдельных записей из удалённых ZIP-архивов HaGRID по HTTP Range."""

from __future__ import annotations

import struct
import urllib.request
from dataclasses import dataclass


@dataclass
class ZipEntry:
    """Метаданные записи ZIP, необходимые для чтения её сжатых байтов."""

    filename: str
    compression: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int


class RemoteHagridArchive:
    """Получать отдельные файлы удалённого ZIP без скачивания всего архива.

    Архив должен поддерживать HTTP-запросы с Range. Поддерживаются методы
    хранения без сжатия и DEFLATE; прочие методы вызывают исключение.
    """

    ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
    ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
    CENTRAL_DIRECTORY_SIGNATURE = b"PK\x01\x02"

    def __init__(self, url: str) -> None:
        """Инициализировать клиент для архива по URL."""
        self.url = url
        self._central_directory: bytes | None = None
        self._archive_size: int | None = None

    def _request_range(self, start: int, end: int) -> bytes:
        """Запросить включительный диапазон байтов удалённого ресурса."""

        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
        )

        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()

    def _get_archive_size(self) -> int:
        """Определить размер архива через HTTP-заголовки Range."""

        if self._archive_size is not None:
            return self._archive_size

        request = urllib.request.Request(self.url, method="HEAD")

        with urllib.request.urlopen(request) as response:
            content_length = response.headers.get("Content-Length")

        if content_length is None:
            raise RuntimeError("Server did not provide Content-Length")

        self._archive_size = int(content_length)

        return self._archive_size

    def _read_central_directory(self) -> bytes:
        """Прочитать центральный каталог ZIP из конца удалённого архива."""

        if self._central_directory is not None:
            return self._central_directory

        archive_size = self._get_archive_size()

        # The ZIP64 End of Central Directory record and its locator
        # are located immediately before the central directory.
        #
        # The exact position is unknown, so inspect the final 1 MB first.
        tail_size = min(1_048_576, archive_size)

        tail_start = archive_size - tail_size
        tail = self._request_range(tail_start, archive_size - 1)

        locator_pos = tail.rfind(self.ZIP64_LOCATOR_SIGNATURE)

        if locator_pos == -1:
            raise RuntimeError("ZIP64 locator not found")

        # ZIP64 locator:
        #
        # signature      4 bytes
        # disk number    4 bytes
        # EOCD offset    8 bytes
        # total disks    4 bytes
        #
        zip64_eocd_offset = struct.unpack_from(
            "<Q",
            tail,
            locator_pos + 8,
        )[0]

        eocd_start = zip64_eocd_offset
        eocd_data = self._request_range(
            eocd_start,
            eocd_start + 56 - 1,
        )

        if not eocd_data.startswith(self.ZIP64_EOCD_SIGNATURE):
            raise RuntimeError("Invalid ZIP64 EOCD record")

        # ZIP64 EOCD:
        #
        # central directory size  = offset 40
        # central directory offset = offset 48
        #
        central_directory_size = struct.unpack_from(
            "<Q",
            eocd_data,
            40,
        )[0]

        central_directory_offset = struct.unpack_from(
            "<Q",
            eocd_data,
            48,
        )[0]

        self._central_directory = self._request_range(
            central_directory_offset,
            central_directory_offset + central_directory_size - 1,
        )

        return self._central_directory

    def _find_entry(self, filename: str) -> ZipEntry:
        """Найти запись по имени; при отсутствии выбросить исключение."""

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
                _crc32,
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
                    compressed_size=compressed_size,
                    uncompressed_size=uncompressed_size,
                    local_header_offset=local_header_offset,
                )

            position = extra_end + comment_length

        raise FileNotFoundError(filename)

    def get_file(self, filename: str) -> bytes:
        """Загрузить и распаковать содержимое записи `filename` в память."""

        entry = self._find_entry(filename)

        # Read the fixed-size part of the local file header.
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
            return compressed_data

        if compression == 8:
            import zlib

            return zlib.decompress(
                compressed_data,
                -15,
            )

        raise NotImplementedError(
            f"Unsupported ZIP compression method: {compression}"
        )
    
    @staticmethod
    def _parse_zip64_offset(extra: bytes) -> int:
        """Извлечь смещение локального заголовка из ZIP64 extra-поля."""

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
