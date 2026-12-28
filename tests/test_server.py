import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        yield c


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def post(client, name, data, kind="application/octet-stream"):
    return client.post("/api/detect", files={"file": (name, data, kind)})


def test_photo(client, photo):
    r = post(client, "a.png", png(photo)).json()
    (face,) = r["faces"]
    assert r["kind"] == "image" and r["fake"] == face["fake"]
    assert face["image"].startswith("data:image/jpeg;base64,")
    if "graph" in face:
        nodes = face["graph"]["side"] ** 2
        assert len(face["graph"]["edges"]) == nodes * 9


def test_the_uploaded_file_decides_the_answer_and_its_name_does_not(client, photo):
    first = post(client, "real.png", png(photo)).json()
    renamed = post(client, "deepfake interview.png", png(photo)).json()
    assert first["fake"] == renamed["fake"]
    blank = post(client, "real.png", png(np.full((200, 200, 3), 90, np.uint8))).json()
    assert blank["verdict"] == "no_face" and blank["fake"] is None and blank["faces"] == []


def test_video(client, video):
    r = post(client, "clip.avi", video.read_bytes()).json()
    assert r["kind"] == "video" and r["frames"] == 16
    assert len(r["faces"]) == 8  # only the second half shows a person
    assert all(f["seconds"] >= 2 for f in r["faces"])
    assert r["fake"] == pytest.approx(np.mean([f["fake"] for f in r["faces"]]), abs=1e-3)


@pytest.mark.parametrize("name", ["x.jpg", "x.mp4"])
def test_broken_files_get_an_error_and_no_verdict(client, name):
    r = post(client, name, b"garbage")
    assert r.status_code == 422 and "could not be read" in r.json()["detail"]


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_BYTES", 10)
    assert post(client, "a.png", b"x" * 11).status_code == 413


def test_page_and_info(client):
    assert "Deepfake detection" in client.get("/").text
    assert client.get("/api/info").json()["unsure"] == [0.3, 0.7]
