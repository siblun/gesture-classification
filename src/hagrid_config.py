"""Базовые URL и соответствие классов удалённым архивам HaGRID."""

V2_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/"
)

MAIN_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid/hagrid_dataset_new_554800/"
)

# URL-карта следует официальному download.py; архив `one` хранит JPEG в корне ZIP.
ARCHIVE_URLS = {
    "call": f"{MAIN_URL}hagrid_dataset/call.zip",
    "dislike": f"{MAIN_URL}hagrid_dataset/dislike.zip",
    "fist": f"{MAIN_URL}hagrid_dataset/fist.zip",
    "four": f"{MAIN_URL}hagrid_dataset/four.zip",
    "like": f"{MAIN_URL}hagrid_dataset/like.zip",
    "ok": f"{MAIN_URL}hagrid_dataset/ok.zip",
    "one": f"{V2_URL}hagrid_v2_zip/one.zip",
    "palm": f"{MAIN_URL}hagrid_dataset/palm.zip",
    "peace": f"{MAIN_URL}hagrid_dataset/peace.zip",
    "stop": f"{MAIN_URL}hagrid_dataset/stop.zip",
}
