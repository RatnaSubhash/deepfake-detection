from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def photo():
    """NASA portrait of Eileen Collins (public domain)."""
    return cv2.imread(str(Path(__file__).parent / "data" / "astronaut.png"))


@pytest.fixture(scope="session")
def video(photo, tmp_path_factory):
    """4 s at 10 fps: two seconds of plain grey, then two seconds of the portrait."""
    path = tmp_path_factory.mktemp("video") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (512, 512))
    for i in range(40):
        writer.write(photo if i >= 20 else np.full_like(photo, 128))
    writer.release()
    return path
