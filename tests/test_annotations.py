from __future__ import annotations

import json
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.annotations import ensure_annotations, extract_train_annotations, validate_annotation_file
from src.prepare_dataset import CLASSES


def make_annotations_zip(path: Path, missing_class: str | None = None) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for class_name in CLASSES:
            if class_name == missing_class:
                continue
            data = {
                f"{class_name}-{index}": {"user_id": f"{class_name}-user-{index}"}
                for index in range(500)
            }
            archive.writestr(
                f"annotations/train/{class_name}.json",
                json.dumps(data),
            )


class FileHandler(BaseHTTPRequestHandler):
    payload = b""
    requests = 0

    def do_GET(self):
        type(self).requests += 1
        range_header = self.headers.get("Range")
        if range_header:
            start = int(range_header.removeprefix("bytes=").removesuffix("-"))
            body = self.payload[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.payload)-1}/{len(self.payload)}")
        else:
            body = self.payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def annotation_server(tmp_path: Path):
    archive_path = tmp_path / "annotations.zip"
    make_annotations_zip(archive_path)
    FileHandler.payload = archive_path.read_bytes()
    FileHandler.requests = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FileHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/annotations.zip"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_download_extract_and_reuse_validated_archive(annotation_server, tmp_path):
    archive_path = tmp_path / "raw" / "annotations.zip"
    output_dir = tmp_path / "raw" / "train"
    ensure_annotations(archive_path, output_dir, annotation_server)
    ensure_annotations(archive_path, output_dir, annotation_server)
    assert len(list(output_dir.glob("*.json"))) == 10
    assert FileHandler.requests == 1


def test_missing_class_is_reported(tmp_path):
    archive_path = tmp_path / "missing.zip"
    make_annotations_zip(archive_path, missing_class="one")
    with pytest.raises(ValueError, match="one"):
        extract_train_annotations(archive_path, tmp_path / "annotations")


def test_archive_paths_are_not_extracted_to_arbitrary_locations(tmp_path):
    archive_path = tmp_path / "traversal.zip"
    make_annotations_zip(archive_path)
    with zipfile.ZipFile(archive_path, "a") as archive:
        archive.writestr("../../train/call.json", "{}")
    with pytest.raises(ValueError, match="call"):
        extract_train_annotations(archive_path, tmp_path / "safe" / "train")
    assert not (tmp_path / "train" / "call.json").exists()


def test_invalid_json_and_missing_user_id_are_reported(tmp_path):
    annotation_path = tmp_path / "call.json"
    annotation_path.write_text(json.dumps({"image": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="user_id"):
        validate_annotation_file(annotation_path, "call")
    annotation_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        validate_annotation_file(annotation_path, "call")


def test_partial_download_resumes(tmp_path, monkeypatch):
    from src import annotations

    archive_path = tmp_path / "annotations.zip"
    archive_path.with_suffix(".zip.part").write_bytes(b"first-")

    class FakeResponse(io.BytesIO):
        status: int
        headers: dict[str, str]

    def fake_open(request, timeout):
        assert request.get_header("Range") == "bytes=6-"
        response = FakeResponse(b"second")
        response.status = 206
        response.headers = {"Content-Range": "bytes 6-11/12"}
        return response

    monkeypatch.setattr(annotations.urllib.request, "urlopen", fake_open)
    # The bytes need only be complete enough to reach ZIP validation; a failing
    # validation confirms the existing partial content was appended.
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        annotations._download_archive("http://fixture/archive.zip", archive_path, tuple(CLASSES))
    assert archive_path.with_suffix(".zip.part").read_bytes() == b"first-second"
