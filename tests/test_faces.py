import cv2
import numpy as np
import pytest

from funet.faces import FaceDetector, UnreadableMedia, crop_face, decode_image, sample_frames


@pytest.fixture(scope="module")
def detector():
    return FaceDetector()


def test_finds_the_face(detector, photo):
    (face,) = detector(photo)
    x0, y0, x1, y1 = face.box
    assert x0 < 222 < x1 and y0 < 115 < y1  # her nose
    assert face.score > 0.9


@pytest.mark.parametrize("left", [0, 400, 1000])
def test_finds_a_small_face_once_in_a_long_frame(detector, photo, left):
    wide = np.zeros((512, 1600, 3), np.uint8)
    wide[:, left : left + 512] = photo
    (face,) = detector(wide)
    assert face.box[0] < left + 222 < face.box[2]
    tall = np.zeros((1600, 512, 3), np.uint8)
    tall[left : left + 512] = photo
    (face,) = detector(tall)
    assert face.box[1] < left + 115 < face.box[3]


@pytest.mark.parametrize("image", [np.full((300, 300, 3), 128, np.uint8), np.zeros((40, 900, 3), np.uint8)])
def test_no_face_means_an_empty_list(detector, image):
    assert detector(image) == []


def test_crop_adds_margin_and_stays_inside_the_image():
    image = np.zeros((100, 100, 3), np.uint8)
    assert crop_face(image, (30, 30, 70, 70)).shape == (49, 53, 3)
    assert crop_face(image, (0, 0, 100, 100)).shape == (100, 100, 3)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_unreadable_images_are_an_error(data):
    with pytest.raises(UnreadableMedia):
        decode_image(data)


def test_frames_are_spread_over_the_whole_video(video):
    seconds = [s for s, _ in sample_frames(video, 8)]
    assert len(seconds) == 8
    assert seconds[0] < 0.5 and seconds[-1] > 3.5


def test_short_videos_are_not_sampled_twice(tmp_path):
    writer = cv2.VideoWriter(str(tmp_path / "s.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    assert len(list(sample_frames(tmp_path / "s.avi", 16))) == 3


def test_unreadable_videos_are_an_error(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(UnreadableMedia):
        list(sample_frames(tmp_path / "bad.mp4"))
