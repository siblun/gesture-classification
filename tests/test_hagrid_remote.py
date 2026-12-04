from __future__ import annotations

import threading
import struct
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.hagrid_remote import RemoteHagridArchive


class RangeHandler(BaseHTTPRequestHandler):
    payload = b""
    ignore_range = False

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        requested = self.headers.get("Range")
        if self.ignore_range or not requested:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)
            return
        start, end = map(int, requested.removeprefix("bytes=").split("-"))
        body = self.payload[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def archive_server(tmp_path: Path):
    archive_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("call/sample.jpg", b"\xff\xd8small-image\xff\xd9")
    RangeHandler.payload = archive_path.read_bytes()
    RangeHandler.ignore_range = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/sample.zip"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_get_file_from_local_zip64_compatible_range_server(archive_server):
    archive = RemoteHagridArchive(archive_server)
    assert archive.get_file("call/sample.jpg") == b"\xff\xd8small-image\xff\xd9"


def test_reads_zip64_end_records(archive_server, tmp_path):
    original_path = tmp_path / "ordinary.zip"
    with zipfile.ZipFile(original_path, "w", zipfile.ZIP_DEFLATED) as source:
        source.writestr("call/sample.jpg", b"zip64-payload")
    data = original_path.read_bytes()
    eocd_offset = data.rfind(b"PK\x05\x06")
    eocd = data[eocd_offset:eocd_offset + 22]
    entries = struct.unpack_from("<H", eocd, 10)[0]
    cd_size = struct.unpack_from("<I", eocd, 12)[0]
    cd_offset = struct.unpack_from("<I", eocd, 16)[0]
    zip64_eocd = struct.pack(
        "<4sQ2H2I4Q",
        b"PK\x06\x06", 44, 45, 45, 0, 0, entries, entries, cd_size, cd_offset,
    )
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, eocd_offset, 1)
    classic_eocd = struct.pack(
        "<4s4H2IH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF,
        0xFFFFFFFF, 0xFFFFFFFF, 0,
    )
    RangeHandler.payload = data[:eocd_offset] + zip64_eocd + locator + classic_eocd
    assert RemoteHagridArchive(archive_server).get_file("call/sample.jpg") == b"zip64-payload"


def test_missing_image_is_reported(archive_server):
    with pytest.raises(FileNotFoundError, match="call/missing.jpg"):
        RemoteHagridArchive(archive_server).get_file("call/missing.jpg")


def test_server_that_ignores_range_is_rejected(archive_server):
    RangeHandler.ignore_range = True
    try:
        with pytest.raises(RuntimeError, match="did not honor HTTP Range"):
            RemoteHagridArchive(archive_server)._request_range(0, 3)
    finally:
        RangeHandler.ignore_range = False


def test_parse_zip64_local_header_offset():
    extra = b"\x01\x00\x08\x00" + (10_178_881_311).to_bytes(8, "little")
    assert RemoteHagridArchive._parse_zip64_offset(extra) == 10_178_881_311
