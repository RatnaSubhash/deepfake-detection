"""Find faces in images and videos. Nothing here ever invents a face: no detection means an empty list."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
# The training faces are crops with some surrounding hair and background.
# These shares of the detector box, added on each side, are the median framing measured there.
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 0.17, 0.12, 0.12
MIN_FACE = 40


class UnreadableMedia(ValueError):
    """The file is not an image or video that OpenCV can decode."""


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the source image
    score: float  # detector confidence
    crop: np.ndarray  # BGR, with margin


class FaceDetector:
    """OpenCV's ResNet-10 SSD face detector."""

    def __init__(self, models: Path = MODELS):
        self.net = cv2.dnn.readNetFromCaffe(
            str(models / "deploy.prototxt"), str(models / "res10_300x300_ssd_iter_140000.caffemodel")
        )

    def __call__(self, image: np.ndarray, min_score: float = 0.6, min_face: int = MIN_FACE) -> list[Face]:
        h, w = image.shape[:2]
        # Pad to a square rather than squeeze: distorted faces are missed.
        boxes = self._boxes(image, 0, 0, max(h, w), min_score)
        short, long = min(h, w), max(h, w)
        if not boxes and long > 1.2 * short:
            # The network sees 300x300, so faces in a wide frame can be too small. Look again closer up.
            for start in np.linspace(0, long - short, int(np.ceil(2 * (long - short) / short)) + 1).astype(int):
                x, y = (int(start), 0) if w > h else (0, int(start))
                boxes += self._boxes(image, x, y, short, min_score)
        faces = []
        for score, box in sorted(boxes, reverse=True):
            if min(box[2] - box[0], box[3] - box[1]) >= min_face and all(overlap(box, f.box) < 0.3 for f in faces):
                faces.append(Face(box, score, crop_face(image, box)))
        return sorted(faces, key=lambda f: f.box[0])

    def _boxes(self, image, x, y, side, min_score):
        """Faces in the square of this side at (x, y); parts outside the image count as black."""
        h, w = image.shape[:2]
        square = image[y : y + side, x : x + side]
        if square.shape[:2] != (side, side):
            square = cv2.copyMakeBorder(square, 0, side - square.shape[0], 0, side - square.shape[1], cv2.BORDER_CONSTANT)
        self.net.setInput(cv2.dnn.blobFromImage(cv2.resize(square, (300, 300)), 1.0, (300, 300), (104, 177, 123)))
        found = []
        for score, *box in self.net.forward()[0, 0, :, 2:7]:
            if score >= min_score:
                x0, y0, x1, y1 = (int(round(float(v) * side)) for v in box)
                found.append((float(score), (max(x0 + x, 0), max(y0 + y, 0), min(x1 + x, w), min(y1 + y, h))))
        return found


def overlap(a, b) -> float:
    """Intersection over union of two boxes."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def crop_face(image: np.ndarray, box) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    mx, mt, mb = (x1 - x0) * MARGIN_X, (y1 - y0) * MARGIN_TOP, (y1 - y0) * MARGIN_BOTTOM
    return image[max(int(y0 - mt), 0) : min(int(y1 + mb), h), max(int(x0 - mx), 0) : min(int(x1 + mx), w)].copy()


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise UnreadableMedia("This file could not be read as an image.")
    return image


def sample_frames(path: str | Path, count: int = 16):
    """Yield (seconds, frame) for up to `count` frames spread evenly over the whole video."""
    video = cv2.VideoCapture(str(path))
    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS) or 25.0
        if not video.isOpened() or total < 1:
            raise UnreadableMedia("This file could not be read as a video.")
        found = False
        # Midpoints of equal slices, so that neither a black first frame nor a missing last one matters.
        for index in sorted({int((i + 0.5) * total / count) for i in range(count)}):
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if ok:
                found = True
                yield index / fps, frame
        if not found:
            raise UnreadableMedia("No frame of this video could be decoded.")
    finally:
        video.release()
