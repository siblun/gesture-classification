from src.hagrid_remote import RemoteHagridArchive


CALL_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid/hagrid_dataset_new_554800/"
    "hagrid_dataset/call.zip"
)

IMAGE_FILENAME = "call/fff0de6d-e13a-46fc-b4da-b6cc30b64193.jpg"


def test_find_entry():
    archive = RemoteHagridArchive(CALL_URL)

    entry = archive._find_entry(IMAGE_FILENAME)

    assert entry.filename == IMAGE_FILENAME
    assert entry.compression == 8
    assert entry.compressed_size == 1_757_399
    assert entry.uncompressed_size == 1_762_697
    assert entry.local_header_offset == 10_178_881_311


def test_get_file():
    archive = RemoteHagridArchive(CALL_URL)

    image_data = archive.get_file(IMAGE_FILENAME)

    assert len(image_data) == 1_762_697
    assert image_data[:2] == b"\xff\xd8"
    assert image_data[-2:] == b"\xff\xd9"